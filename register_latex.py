#!/usr/bin/env python
"""Qanat action: stage a figure for the HDR LaTeX dissertation.

Copies the PGFPlots .tex + merged provenance JSON from a qanat run directory
into ./hdr_exports/<exp_name>/<id>/.  The user then syncs hdr_exports/ into the
dissertation repo's gfx/generated/ with `just sync-figures` when on the
right machine.

Run via qanat:
    qanat action run <exp> register <run_id> -- \\
        --id <fig-id> [--stem <stem>] [--seed-label deterministic] [--embed-npy]

Or directly (for testing):
    uv run python register_latex.py \\
        --storage_path results/sar_det_off_gauss/run_1 \\
        --id det-gauss-scene1 --seed-label deterministic

The action is intentionally repo-agnostic: it only writes to ./hdr_exports/
so it works on any machine (cluster, laptop, remote) without needing the
dissertation repo to be present.

Sync command (from the repo root):
    just sync-figures          # new figures only — never overwrites a tweaked plot.tex
    just sync-figure <exp> <id>  # deliberate replacement, keeps a .bak

Requires a PGFPlots .tex file in the run directory (produced by --export-tikz
or --tikz when running the experiment).  The exporter .json sidecar is optional
— if absent, provenance is taken from qanat's info.yaml only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("PyYAML not found — run: uv add pyyaml --dev")

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--storage_path", required=True,
    help="Run directory injected by qanat (e.g. results/exp_name/run_1).")
parser.add_argument("--id", required=True, dest="fig_id",
    help="Stable figure id used in LaTeX, e.g. 'scm-mean-error'. "
         "Becomes hdr_exports/<exp>/<id>/ and gfx/generated/<exp>/<id>/ in the hdr repo.")
parser.add_argument("--stem", default=None,
    help="Base filename of the .tex (without extension). "
         "Auto-detected when exactly one .tex is present; required when several exist.")
parser.add_argument("--seed-label", default=None, dest="seed_label",
    help="Seed value for deterministic experiments (e.g. '--seed-label deterministic'). "
         "Required when the run has no 'seed' in its exporter sidecar args.")
parser.add_argument("--embed-npy", action="store_true", dest="embed_npy",
    help="Also copy the .npy data array (for \\embedfigdata in LaTeX).")
parser.add_argument("--assets", default=None,
    help="Directory holding the figure's files (tables, PNG tiles, LaTeX bodies) when the "
         "figure is hand-drawn in the dissertation and the run has no .tex of its own. "
         "They are copied as they are, and the run's real command lines are recorded.")
parser.add_argument("--from-run", action="append", default=[], dest="from_run",
    help="Further run directory whose commands also feed the figure (repeatable).")
parser.add_argument("--only", default="**/",
    help="With --assets: glob, ending in '/', of the sub-directories whose commands count.")
parser.add_argument("--command", action="append", default=[],
    help="With --assets: 'commit::command line', instead of what the run recorded (repeatable).")
parser.add_argument("--note", default=None,
    help="One sentence shown with the commands on the experiment page.")
parser.add_argument("--export-dir", default="hdr_exports", dest="export_dir",
    help="Local staging directory for LaTeX exports. Default: ./hdr_exports")
args = parser.parse_args()



def public(v):
    """Provenance without machine paths: this repository is public."""
    if isinstance(v, dict):
        return {k: public(x) for k, x in v.items() if k != "host"}
    if isinstance(v, list):
        return [public(x) for x in v]
    if isinstance(v, str):
        v = re.sub(re.escape(str(Path(__file__).resolve().parent)) + r"/?", "", v)
        return re.sub(r"/(?:Users|home)/\S*?(?:(results/\S+)|([^/\s]+))(?=\s|$)",
                      lambda m: m.group(1) or f"<data>/{m.group(2)}", v)
    return v


# ── Resolve paths ─────────────────────────────────────────────────────────────
run_dir = Path(args.storage_path).resolve()
if not run_dir.is_dir():
    sys.exit(f"✗  Run directory not found: {run_dir}")

export_base = Path(args.export_dir)
fig_id = args.fig_id

# ── Read qanat info.yaml ──────────────────────────────────────────────────────
info_path = run_dir / "info.yaml"
if not info_path.exists():
    sys.exit(f"✗  info.yaml not found in {run_dir}")
info = yaml.safe_load(info_path.read_text())

exp_name   = run_dir.parent.name
run_id     = info.get("run_id", "?")
commit_sha = info.get("commit_sha", "unknown")
start_times = info.get("start_time", [])
run_date   = str(start_times[0])[:10] if start_times else "unknown"

# ── Hand-drawn figure: files from --assets, commands from the run(s) ──────────
if args.assets:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "docs" / "scripts"))
    from run_commands import collect

    if args.command:
        commands = [dict(zip(("commit", "cmd"), c.split("::", 1))) for c in args.command]
    else:
        commands = [c for d in [run_dir, *map(Path, args.from_run)] for c in collect(d, args.only)]
    if not commands:
        sys.exit(f"✗  No command line recorded under {run_dir}: add `commands:` to its info.yaml")
    # The outputs know better than info.yaml which checkout they came from.
    shas = {c["commit"] for c in commands}
    commit_sha = shas.pop() if len(shas) == 1 else str(commit_sha)
    dest_dir = export_base / exp_name / fig_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    assets = Path(args.assets).resolve()
    old = {}
    if (assets / "prov.json").exists():
        old = json.loads((assets / "prov.json").read_text())
    for f in sorted(assets.iterdir()):
        if f.is_file() and f.name != "prov.json" and f.suffix != ".bak" and f.parent != dest_dir.resolve():
            shutil.copy2(f, dest_dir / f.name)
    side = next((json.loads(q.read_text()) for q in sorted(run_dir.glob("*.json"))
                 if q.name != "group_info.json" and '"args"' in q.read_text()), {})
    prov = {**{k: v for k, v in old.items() if k != "hdr"},
            **({"args": side["args"]} if side.get("args") else {}),
            "commands": commands,
            "hdr": {**old.get("hdr", {}), "id": fig_id, "exp": exp_name, "run_id": run_id,
                    "commit_sha": commit_sha, "sha_short": commit_sha[:7] + "*" * commit_sha.endswith("*"),
                    "run_date": run_date, "run_month": run_date[:7],
                    "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}}
    if args.note:
        prov["note"] = args.note
    prov["hdr"].setdefault("seed", args.seed_label or "deterministic")
    prov["hdr"].setdefault("embed_npy", False)
    (dest_dir / "prov.json").write_text(json.dumps(public(prov), indent=2, default=str, ensure_ascii=False))
    print(f"Staged '{fig_id}' ({len(commands)} command(s)) in {dest_dir}/")
    sys.exit(0)

# ── Find .tex sidecar in run dir ──────────────────────────────────────────────
tex_files = sorted(p for p in run_dir.glob("*.tex")
                   if not p.name.startswith("_"))
if not tex_files:
    sys.exit(
        "✗  No .tex figure found in:\n"
        f"   {run_dir}\n"
        "\n"
        "   Rerun the experiment with --export-tikz (or --tikz) to produce a\n"
        "   PGFPlots .tex file, then register again.\n"
        "\n"
        "   For MC experiments (mc.py / hdrlib.core.mc): pass --tikz\n"
        "   For detection experiments (offline_*.py):    pass --export-tikz\n"
        "   For context scripts:                         use --storage_path <run_dir>"
    )

if args.stem:
    tex_path = run_dir / f"{args.stem}.tex"
    if not tex_path.exists():
        sys.exit(f"✗  {args.stem}.tex not found in {run_dir}")
else:
    if len(tex_files) > 1:
        names = "\n    ".join(p.stem for p in tex_files)
        sys.exit(
            f"✗  Multiple .tex files in {run_dir} — pick one with --stem:\n"
            f"    {names}"
        )
    tex_path = tex_files[0]

stem = tex_path.stem

# ── Read exporter sidecar .json (optional) ────────────────────────────────────
json_path = run_dir / f"{stem}.json"
npy_path  = run_dir / f"{stem}.npy"

sidecar: dict = {}
if not json_path.exists():
    # A run may export several figures from one result set, in which case the
    # .tex carries a figure suffix ("<stem>_mse.tex") that the sidecar does not
    # ("<stem>.json"). Fall back to the longest sidecar stem that prefixes the
    # figure stem, so provenance is still picked up.
    candidates = [q for q in run_dir.glob("*.json")
                  if stem.startswith(q.stem) and q.name != "group_info.json"]
    if candidates:
        json_path = max(candidates, key=lambda q: len(q.stem))
        npy_path = run_dir / f"{json_path.stem}.npy"

if json_path.exists():
    sidecar = json.loads(json_path.read_text())
else:
    print(f"  (no .json sidecar found — using qanat info.yaml for provenance only)")

# ── Seed validation ───────────────────────────────────────────────────────────
sidecar_args = sidecar.get("args", {})
seed_val = sidecar_args.get("seed")
if seed_val is None and args.seed_label is None:
    sys.exit(
        f"✗  No 'seed' found in {json_path.name if json_path.exists() else 'sidecar'}\n"
        "\n"
        "   For deterministic experiments, pass:  --seed-label deterministic\n"
        "   For stochastic experiments without a sidecar, pass: --seed-label <value>\n"
        "   For stochastic experiments with a sidecar, rerun with --seed <N>."
    )
seed_str = str(seed_val) if seed_val is not None else args.seed_label

# ── Build merged provenance dict ──────────────────────────────────────────────
sha_short = commit_sha[:7] if len(commit_sha) >= 7 else commit_sha
run_month = run_date[:7]  # YYYY-MM for the LaTeX stamp

prov = {
    **sidecar,
    "hdr": {
        "id":            fig_id,
        "exp":           exp_name,
        "run_id":        run_id,
        "commit_sha":    commit_sha,
        "sha_short":     sha_short,
        "run_date":      run_date,
        "run_month":     run_month,
        "seed":          seed_str,
        "embed_npy":     args.embed_npy,
        "registered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    },
}

# ── Write into hdr_exports/ ───────────────────────────────────────────────────
dest_dir = export_base / exp_name / fig_id
dest_dir.mkdir(parents=True, exist_ok=True)

(dest_dir / "prov.json").write_text(json.dumps(public(prov), indent=2, default=str))

# Copy assets referenced by the .tex (PNGs from matplot2tikz, etc.)
# Sanitize filenames (_ -> -) and rewrite paths relative to dissertation root.
tex_content = tex_path.read_text()
asset_patterns = re.findall(r'\{([^}]+\.(?:png|jpg|jpeg|pdf|eps))\}', tex_content)
dest_rel = f"gfx/generated/{exp_name}/{fig_id}"
copied_assets = []
for asset_name in set(asset_patterns):
    asset_path = tex_path.parent / asset_name
    if asset_path.exists():
        clean_name = asset_name.replace("_", "-")
        shutil.copy2(asset_path, dest_dir / clean_name)
        tex_content = tex_content.replace(
            "{" + asset_name + "}",
            "{" + dest_rel + "/" + clean_name + "}",
        )
        copied_assets.append(clean_name)

(dest_dir / "plot.tex").write_text(tex_content)

# Data tables (*.dat) next to the .tex: hand-written figures in the dissertation
# read them directly from gfx/generated/<exp>/<id>/.
for table in sorted(tex_path.parent.glob("*.dat")):
    shutil.copy2(table, dest_dir / table.name)
    copied_assets.append(table.name)

print(f"Written to {dest_dir}/")
print(f"  plot.tex")
print(f"  prov.json")
for a in sorted(copied_assets):
    print(f"  {a}")

if args.embed_npy:
    if npy_path.exists():
        shutil.copy2(npy_path, dest_dir / "data.npy")
        print(f"  data.npy")
    else:
        print(f"  [warn] --embed-npy requested but {npy_path.name} not found; skipping.")

# ── Regenerate hdr_exports/figures.toml from all prov.json files ─────────────
toml_path = export_base / "figures.toml"
header = [
    "# figures.toml — staged figures for the HDR dissertation",
    "# Auto-generated from prov.json files — do not edit by hand.",
    "#",
    "# Sync with `just sync-figures` (new figures only) — never a bare rsync.",
    "",
]

entries: list[str] = []
for prov_file in sorted(export_base.rglob("prov.json")):
    prov_data = json.loads(prov_file.read_text())
    h = prov_data.get("hdr", {})
    fid = h.get("id", prov_file.parent.name)
    entries += [
        f"[figures.{fid}]",
        f'exp       = "{h.get("exp", "")}"',
        f'run_id    = {h.get("run_id", "?")}',
        f'sha       = "{h.get("sha_short", "")}"',
        f'run_date  = "{h.get("run_date", "")}"',
        f'seed      = "{h.get("seed", "")}"',
        f"embed_npy = {'true' if h.get('embed_npy') else 'false'}",
        "",
    ]

toml_path.write_text("\n".join(header + entries))
print(f"  {toml_path}  (regenerated from {len(entries) // 8} figure(s))")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n✓  Staged '{fig_id}'")
print(f"   exp={exp_name}  run={run_id}  sha={sha_short}  seed={seed_str}")
print()
print(f"Copy to the hdr repo when ready:")
print(f"  just sync-figures            # new figures only, never overwrites")
print(f"  just sync-figure {exp_name} {fig_id}   # if replacing an already-synced figure")
print(f"Then in the Dissertation repo:")
print(f"  just figures   # regenerate figures.toml")
print()
print(f"In your chapter:")
print(f"  \\begin{{figure}}")
print(f"    \\input{{gfx/generated/{exp_name}/{fig_id}/plot.tex}}")
print(f"    \\caption{{...\\dataref{{{fig_id}}}}}")
print(f"  \\end{{figure}}")
