"""Re-run every registered dissertation figure with its recorded arguments.

Each ``hdr_exports/<exp>/<id>/prov.json`` stores the script and the exact
argparse namespace that produced the figure. This tool rebuilds the command
line from it (asking the script's own ``--help`` which option spellings
exist), runs it into a fresh directory, and compares two such directories
array by array.

    uv run python -m tests.reference.replay_figures list
    uv run python -m tests.reference.replay_figures run  --out /path/baseline [--only sonar_] [--max-seconds 120]
    uv run python -m tests.reference.replay_figures compare /path/baseline /path/after

The figures used for the comparison are the *data* files the scripts write
(``*.npz``), not the rendered ``.tex``: a figure is right if its numbers are.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "hdr_exports"

# Keys of the recorded namespace that are about *where* or *how* to run, not
# *what* to compute. They are replaced or dropped.
_OUTPUT_KEYS = {"storage_path", "export_path", "output_dir"}
_DROP_KEYS = {"show_interactive", "n_workers", "debug"}

# Options whose dest differs from their spelling (hdrlib/sonar/mc.py): the
# clutter model is a pair of store_const flags, K is spelled --K.
_SPECIAL = {
    "clutter": lambda v: ["--gaussian"] if v == "gaussian" else ["--k-dist"],
    "K_secondary": lambda v: ["--K", str(v)],
}


# hdrlib modules that do not compute: a script importing only these cannot be
# affected by a change in hdrlib's numerics, and need not be replayed for it.
_PRESENTATION = {"hdrlib.core.exporter", "hdrlib.core.plot_style", "hdrlib.core.plotly_style",
                 "hdrlib.core.logging_config"}


def computes_with_hdrlib(script: str) -> bool:
    src = (ROOT / script).read_text()
    mods = {a or b for a, b in re.findall(r"from (hdrlib[\w.]*) import|^import (hdrlib[\w.]*)", src, re.M)}
    return bool(mods - _PRESENTATION)


def figures(only=None, hdrlib_only=False):
    out = []
    for p in sorted(EXPORTS.glob("*/*/prov.json")):
        d = json.loads(p.read_text())
        exp, fid = p.parts[-3], p.parts[-2]
        if only and not any(f"{exp}/{fid}".startswith(o) for o in only):
            continue
        script = d.get("script", "")
        # Recorded scripts carry the absolute path of the machine that ran
        # them; keep the part relative to the repository.
        m = re.search(r"/([1-4]-[a-z]+/.*\.py)$", script)
        if not m:
            raise ValueError(f"{p}: cannot locate script {script!r} in the repo")
        if hdrlib_only and not computes_with_hdrlib(m.group(1)):
            continue
        out.append(dict(exp=exp, id=fid, script=m.group(1), args=d.get("args", {}),
                        elapsed=d.get("elapsed_s")))
    return out


def _options(script: str) -> set[str]:
    """Option strings the script's parser accepts, from its --help."""
    r = subprocess.run([sys.executable, script, "--help"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    return set(re.findall(r"(--[A-Za-z0-9][A-Za-z0-9_-]*)", r.stdout))


def build_argv(fig, out_dir: Path, opts: set[str]) -> list[str]:
    argv = []

    def flag(key):
        for cand in (f"--{key.replace('_', '-')}", f"--{key}"):
            if cand in opts:
                return cand
        return None

    for key, val in fig["args"].items():
        if key in _OUTPUT_KEYS or key in _DROP_KEYS or val is None:
            continue
        if key in _SPECIAL:
            argv += _SPECIAL[key](val)
            continue
        f = flag(key)
        if f is None:
            raise KeyError(f"{fig['exp']}: recorded arg {key!r} has no CLI option")
        if isinstance(val, bool):
            neg = f"--no-{f[2:]}"
            if val:
                argv.append(f)
            elif neg in opts:
                argv.append(neg)
            continue
        if isinstance(val, list):
            argv += [f, *map(str, val)]
        else:
            argv += [f, str(val)]
    for key in ("storage_path", "export_path", "output_dir"):
        f = flag(key)
        if f and key in fig["args"]:
            argv += [f, str(out_dir)]
    return argv


def run(out: Path, only=None, max_seconds=None, hdrlib_only=False):
    out.mkdir(parents=True, exist_ok=True)
    log = {}
    for fig in figures(only, hdrlib_only):
        name = f"{fig['exp']}/{fig['id']}"
        if max_seconds is not None and (fig["elapsed"] or 0) > max_seconds:
            print(f"  skip {name:45s} (recorded {fig['elapsed']:.0f}s > {max_seconds}s)")
            continue
        d = out / fig["exp"] / fig["id"]
        d.mkdir(parents=True, exist_ok=True)
        argv = build_argv(fig, d, _options(fig["script"]))
        cmd = [sys.executable, fig["script"], *argv]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           env={**__import__("os").environ, "MPLBACKEND": "Agg"})
        dt = time.perf_counter() - t0
        (d / "cmd.txt").write_text(" ".join(cmd) + "\n")
        (d / "stdout.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
        n = len(list(d.rglob("*.npz")))
        status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
        print(f"  {name:45s} {dt:8.1f}s  {status}  {n} npz")
        log[name] = dict(seconds=round(dt, 1), returncode=r.returncode, npz=n)
    (out / "replay.json").write_text(json.dumps(log, indent=2))


def compare(a: Path, b: Path, rtol=1e-8, atol=1e-10) -> int:
    problems, checked = [], 0
    for fa in sorted(a.rglob("*.npz")):
        rel = fa.relative_to(a)
        fb = b / rel
        if not fb.exists():
            problems.append(f"{rel}: missing in {b}")
            continue
        # Both files were just written by this repo's own scripts (some store
        # object arrays of metadata), so allowing pickle here is safe.
        za, zb = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
        for k in za.files:
            checked += 1
            if k not in zb.files:
                problems.append(f"{rel}:{k} missing")
                continue
            x, y = za[k], zb[k]
            if x.dtype == object or x.dtype.kind in "USb":
                if not (x.shape == y.shape and np.all(x == y)):
                    problems.append(f"{rel}:{k} differs (exact compare)")
            elif x.shape != y.shape:
                problems.append(f"{rel}:{k} shape {y.shape} != {x.shape}")
            elif not np.allclose(y, x, rtol=rtol, atol=atol, equal_nan=True):
                d = np.nanmax(np.abs(y - x))
                problems.append(f"{rel}:{k} max |Δ| {d:.3e}")
    print(f"{checked} arrays compared, {len(problems)} problems")
    for p in problems:
        print("  ✗", p)
    return 1 if problems else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("--only", nargs="*")
    s.add_argument("--hdrlib-only", action="store_true")
    s = sub.add_parser("run")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--only", nargs="*", help="exp/id prefixes")
    s.add_argument("--max-seconds", type=float, default=None,
                   help="skip figures whose recorded run took longer")
    s.add_argument("--hdrlib-only", action="store_true",
                   help="skip scripts that only use hdrlib to export or style figures")
    s = sub.add_parser("compare")
    s.add_argument("a", type=Path)
    s.add_argument("b", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "list":
        for f in figures(a.only, a.hdrlib_only):
            print(f"{f['exp']}/{f['id']:22s} {f['elapsed'] or 0:8.1f}s  {f['script']}")
        return 0
    if a.cmd == "run":
        run(a.out, a.only, a.max_seconds, a.hdrlib_only)
        return 0
    return compare(a.a, a.b)


if __name__ == "__main__":
    sys.exit(main())
