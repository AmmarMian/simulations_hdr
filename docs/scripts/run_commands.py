"""Recover the command lines behind a run, for provenance records.

Three sources, in order of trust:

1. ``commands:`` in the run's info.yaml (written by qanat, or by hand when a run
   was imported);
2. the info.yaml of nested qanat runs, when several were imported as one;
3. the exporter sidecars (``{"script", "args", "git_sha"}``) next to each output.

Output locations are dropped and machine paths reduced to ``<data>/name``: they
only mean something on the machine that ran the experiment.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO_ROOT = Path(__file__).resolve().parents[2]

# Where the output went and how it was shown: no effect on what was computed.
_DROP = {"storage_path", "export_path", "output_dir", "show_interactive", "export",
         "export_tikz", "quiet", "log_debug", "report_memory", "debug",
         "axis_width", "axis_height", "figure_width"}
_CHAPTER = re.compile(r"(?:^|/)([1-4]-(?:context|detection|learning|deeplearning)/.*)$")


def clean(cmd: str) -> str:
    cmd = " ".join(cmd.split())
    cmd = re.sub(r"\s--(?:storage[_-]path|export[_-]path)\s+\S+", "", cmd)
    return re.sub(r"(?<![\w<.])/(?:home|Users|private|uds_data)/\S*?([^/\s]+)(?=\s|$)", r"<data>/\1", cmd)


def _from_sidecar(side: dict) -> str | None:
    from gen_experiment_index import extract_args
    m = _CHAPTER.search(side.get("script", ""))
    if not m or not isinstance(side.get("args"), dict):
        return None
    rel = m.group(1)
    on, off = {}, {}
    for a in extract_args(rel):
        flag = next((n for n in a["names"] if n.startswith("--")), a["names"][0])
        dest = a.get("dest") or flag.lstrip("-").replace("-", "_")
        (off if a.get("action") == "store_false" else on)[dest] = flag
    out = [f"uv run python {rel}"]
    for dest, v in side["args"].items():
        if dest in _DROP or v is None:
            continue
        if isinstance(v, bool):
            if v and dest in on:
                out.append(on[dest])
            elif not v and dest in off:
                out.append(off[dest])
            continue
        # A seed list supersedes the parser's default single seed.
        if dest == "seed" and side["args"].get("seeds"):
            continue
        flag = on.get(dest, "--" + dest.replace("_", "-"))
        v = " ".join(map(str, v)) if isinstance(v, list) else str(v)
        out.append(f"{flag} {v}")
    return clean(" ".join(out))


def collect(run_dir: Path, pattern: str = "**/") -> list[dict]:
    """[{"cmd", "commit"}] for a run; ``pattern`` restricts the sub-directories."""
    info = yaml.safe_load((run_dir / "info.yaml").read_text())
    if info.get("commands"):
        return [c if isinstance(c, dict) else {"cmd": clean(c), "commit": str(info["commit_sha"])}
                for c in info["commands"]]
    found = []
    for p in sorted(run_dir.glob(pattern + "info.yaml")):
        if p.parent == run_dir:
            continue
        sub = yaml.safe_load(p.read_text())
        found += [{"cmd": clean(c), "commit": str(sub["commit_sha"])} for c in sub.get("commands", [])]
    if not found:
        for p in sorted(run_dir.glob(pattern + "*.json")):
            try:
                side = json.loads(p.read_text())
            except ValueError:
                continue
            cmd = _from_sidecar(side) if isinstance(side, dict) else None
            if cmd:
                sha = side.get("git_sha") or ""
                found.append({"cmd": cmd, "commit": sha if sha not in ("", "unknown") else str(info["commit_sha"])})
    seen, out = set(), []
    for c in found:
        if (c["cmd"], c["commit"]) not in seen:
            seen.add((c["cmd"], c["commit"]))
            out.append(c)
    return out
