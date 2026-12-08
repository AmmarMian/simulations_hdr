"""Frozen reference outputs for the Array API migration.

Every *case* is a small, deterministic call into ``hdrlib`` on one backend.
Its inputs are drawn from a seeded NumPy generator and moved to the backend
with :func:`put`, so they are bit-identical across runs; its outputs are
recorded once on the code *before* a refactor and compared after it.

The recorded files live in ``tests/reference/data/<backend>.npz`` and are the
contract of the migration: a refactor may change how a case *calls* hdrlib
(the case bodies), never what it feeds it (the inputs) nor what it must
return (the data files and :data:`TOLERANCES`).

Usage::

    uv run python -m tests.reference.harness record --backend numpy
    uv run python -m tests.reference.harness check  --backend torch-cpu
    uv run python -m tests.reference.harness list

``pytest tests/test_reference.py`` runs ``check`` for every backend that has a
recorded file and is available on the machine.

Writing a case
--------------
::

    @case("estimation.scm")
    def _(backend):
        X = rng(0).standard_normal((4, 30, 5))
        return {"cov": SCMEstimator(backend_name=backend).fit(put(X, backend))}

* Return a dict of arrays (any backend, any shape) or of Python scalars.
  Nested dicts/tuples are flattened to ``a/b/0`` keys.
* Draw inputs only from :func:`rng` (NumPy) so they never depend on the
  backend's own generator. When the code under test samples internally with a
  backend RNG, pass a fixed seed; the output is then backend-specific, which is
  fine since references are recorded per backend.
* An exception raised by the case is recorded as the reference (type name
  only). If the code is *meant* to refuse a backend (``require_double`` on
  MPS), that refusal is part of the contract.
* Keep cases small: whole run per backend should stay under a minute.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

DATA_DIR = Path(__file__).parent / "data"

# ── Tolerances ────────────────────────────────────────────────────────────────
# Keyed by the *recorded* dtype's precision. A refactor reorders floating-point
# operations (einsum → matmul, a different reduction order), so bit-equality is
# not the bar; these bounds are a few orders of magnitude above that noise and
# far below any numerical change that would show in a figure. Iterative
# algorithms are given the same bound: they converge to the same fixed point.
TOLERANCES = {
    64: dict(rtol=1e-8, atol=1e-10),  # float64 / complex128
    32: dict(rtol=2e-4, atol=1e-5),   # float32 / complex64 (MPS, Metal)
    16: dict(rtol=1e-2, atol=1e-3),
}


# ── Registry ──────────────────────────────────────────────────────────────────


@dataclass
class Case:
    name: str
    fn: Callable
    backends: tuple[str, ...] | None = None  # None: every backend
    tol: dict = field(default_factory=dict)  # per-case override, reviewed


CASES: dict[str, Case] = {}


def case(name: str, backends: tuple[str, ...] | None = None, **tol):
    """Register a reference case. ``tol`` overrides need a comment saying why."""

    def deco(fn):
        if name in CASES:
            raise ValueError(f"duplicate reference case {name!r}")
        CASES[name] = Case(name, fn, backends, tol)
        return fn

    return deco


def load_cases() -> dict[str, Case]:
    """Import every ``cases_*.py`` module next to this file."""
    pkg = Path(__file__).parent
    for mod in sorted(pkgutil.iter_modules([str(pkg)]), key=lambda m: m.name):
        if mod.name.startswith("cases_"):
            importlib.import_module(f"tests.reference.{mod.name}")
    return CASES


# ── Helpers for case bodies ───────────────────────────────────────────────────


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def crandn(seed: int, shape) -> np.ndarray:
    """Circular complex Gaussian, complex128."""
    g = rng(seed)
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)) / np.sqrt(2)


def hpd(seed: int, p: int, batch=(), complex_: bool = True) -> np.ndarray:
    """Well-conditioned random Hermitian (or symmetric) positive definite matrices."""
    g = rng(seed)
    shape = tuple(batch) + (p, p)
    A = g.standard_normal(shape) + (1j * g.standard_normal(shape) if complex_ else 0)
    return A @ np.conj(np.swapaxes(A, -1, -2)) / p + np.eye(p)


def put(x, backend: str):
    """Move a NumPy input to *backend*.

    The one place a case touches the backend layer for data placement.
    """
    from hdrlib.core.devices import to_device

    return to_device(x, backend)


# Backends with no references of their own, checked against another's.
# array-api-strict computes in float64 like numpy, so numpy's references apply.
REFERENCE_FOR = {"array-api-strict": "numpy"}

# Case-name prefixes whose code has been migrated to the standard, and which
# must therefore also pass on array-api-strict against numpy's references.
# Each migration step adds its prefixes here; at the end it covers everything.
STRICT_READY: tuple[str, ...] = (
    "core.manifolds",
    "core.elliptical",
    "core.estimation",
    "core.simulation",
    "core.detection",
    "sar.",
    "sonar.",
    "learning.",
    "tiling.",
    "smoke.scm",
)


def available_backends() -> list[str]:
    out = ["numpy", "torch-cpu"]
    try:
        import array_api_strict  # noqa: F401

        out.append("array-api-strict")
    except ImportError:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            out.append("torch-cuda")
        if torch.backends.mps.is_available():
            out.append("torch-mps")
    except ImportError:
        pass
    try:
        import cupy

        if cupy.cuda.is_available():
            cupy.zeros(1) + 1  # kernels actually launch (fails on too-old drivers)
            out.append("cupy")
    except Exception:
        pass
    try:
        import jax

        out.append("jax-cpu")
        if any(d.platform == "gpu" for d in jax.devices()):
            out.append("jax-cuda")
    except Exception:
        pass
    return out


# ── Flattening ────────────────────────────────────────────────────────────────


def _to_numpy(x):
    from hdrlib.core.devices import to_numpy

    if isinstance(x, (bool, int, float, complex, np.generic)):
        return np.asarray(x)
    return to_numpy(x)


def _flatten(prefix: str, obj, out: dict):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}/{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            _flatten(f"{prefix}/{i}", v, out)
    elif obj is None:
        out[prefix] = np.asarray("None")
    else:
        out[prefix] = np.array(_to_numpy(obj), copy=True)


def run_case(c: Case, backend: str) -> dict[str, np.ndarray]:
    """Run one case; an exception becomes the single key ``!raises``."""
    try:
        result = c.fn(backend)
    except Exception as e:  # noqa: BLE001 — recorded, not swallowed
        return {"!raises": np.asarray(type(e).__name__), "!message": np.asarray(str(e)[:500])}
    if not isinstance(result, dict):
        result = {"out": result}
    out: dict[str, np.ndarray] = {}
    _flatten("", result, out)
    return out


# ── Record / check ────────────────────────────────────────────────────────────


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _versions() -> dict:
    v = {"python": platform.python_version(), "numpy": np.__version__}
    for lib in ("torch", "jax", "cupy"):
        try:
            v[lib] = importlib.import_module(lib).__version__
        except Exception:
            pass
    return v


def _selected(cases, backend, only):
    for c in cases.values():
        if c.backends is not None and backend not in c.backends:
            continue
        if only and not any(c.name.startswith(o) for o in only):
            continue
        yield c


def record(backend: str, only=None) -> Path:
    if backend in REFERENCE_FOR:
        raise ValueError(f"{backend} is checked against {REFERENCE_FOR[backend]}'s references, not recorded")
    cases = load_cases()
    path = DATA_DIR / f"{backend}.npz"
    existing = dict(np.load(path, allow_pickle=False)) if (only and path.exists()) else {}
    meta = {"git": _git_sha(), "versions": _versions(), "backend": backend, "cases": {}}
    if existing and "!meta" in existing:
        meta["cases"] = json.loads(str(existing["!meta"]))["cases"]
    arrays = {k: v for k, v in existing.items() if k != "!meta"}
    for c in _selected(cases, backend, only):
        for k in [k for k in arrays if k.split("::")[0] == c.name]:
            del arrays[k]
        t0 = time.perf_counter()
        res = run_case(c, backend)
        dt = time.perf_counter() - t0
        for k, v in res.items():
            arrays[f"{c.name}::{k}"] = v
        status = f"raises {res['!raises']}" if "!raises" in res else f"{len(res)} arrays"
        meta["cases"][c.name] = {"seconds": round(dt, 3), "status": status}
        print(f"  {c.name:55s} {dt:6.2f}s  {status}")
    arrays["!meta"] = np.asarray(json.dumps(meta))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"→ {path} ({path.stat().st_size / 1e6:.2f} MB, {len(meta['cases'])} cases)")
    return path


def _bits(dtype: np.dtype) -> int:
    if dtype.kind == "c":
        return dtype.itemsize * 4
    return dtype.itemsize * 8


def compare(name: str, ref: dict, new: dict, tol: dict) -> list[str]:
    """Return a list of human-readable mismatches (empty if the case passes)."""
    errs = []
    if set(ref) != set(new):
        missing, extra = sorted(set(ref) - set(new)), sorted(set(new) - set(ref))
        if "!raises" in ref or "!raises" in new:
            r = str(ref.get("!raises", "nothing"))
            n = str(new.get("!raises", "nothing"))
            msg = str(new.get("!message", ""))
            return [f"{name}: reference raised {r}, now raised {n} {msg[:200]}"]
        return [f"{name}: keys differ (missing {missing}, extra {extra})"]
    for k in sorted(ref):
        if k == "!message":
            continue
        a, b = ref[k], new[k]
        if k == "!raises":
            if str(a) != str(b):
                errs.append(f"{name}: raised {b}, reference raised {a}")
            continue
        if a.shape != b.shape:
            errs.append(f"{name}/{k}: shape {b.shape} != reference {a.shape}")
            continue
        if a.dtype.kind in "biuUSO" or b.dtype.kind in "biuUSO":
            if not np.array_equal(a, b):
                errs.append(f"{name}/{k}: {int(np.sum(a != b))} entries differ (exact compare)")
            continue
        if np.iscomplexobj(a) != np.iscomplexobj(b):
            errs.append(f"{name}/{k}: dtype {b.dtype} != reference {a.dtype}")
            continue
        t = {**TOLERANCES[_bits(a.dtype)], **tol}
        if not np.allclose(b, a, equal_nan=True, **t):
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.abs(b - a)
                rel = np.nanmax(d / np.maximum(np.abs(a), t["atol"]))
            errs.append(f"{name}/{k}: max |Δ| {np.nanmax(d):.3e}, max rel {rel:.3e} (tol {t})")
        elif b.dtype != a.dtype:
            errs.append(f"{name}/{k}: dtype {b.dtype} != reference {a.dtype}")
    return errs


def load_reference(backend: str) -> tuple[dict, dict]:
    path = DATA_DIR / f"{backend}.npz"
    data = dict(np.load(path, allow_pickle=False))
    meta = json.loads(str(data.pop("!meta")))
    grouped: dict[str, dict] = {}
    for k, v in data.items():
        cname, key = k.split("::", 1)
        grouped.setdefault(cname, {})[key] = v
    return grouped, meta


def check(backend: str, only=None) -> int:
    cases = load_cases()
    ref, meta = load_reference(REFERENCE_FOR.get(backend, backend))
    print(f"reference recorded at {meta['git']} with {meta['versions']}")
    failures, ran = [], 0
    for c in _selected(cases, backend, only):
        if c.name not in ref:
            print(f"  {c.name:55s} NEW (no reference)")
            continue
        ran += 1
        errs = compare(c.name, ref[c.name], run_case(c, backend), c.tol)
        print(f"  {c.name:55s} {'ok' if not errs else 'FAIL'}")
        failures += errs
    missing = sorted(set(ref) - {c.name for c in cases.values()})
    for m in missing:
        failures.append(f"{m}: case was removed or renamed")
    print(f"\n{ran} cases checked, {len(failures)} problems")
    for f in failures:
        print("  ✗", f)
    return 1 if failures else 0


def selftest(backend: str, only=None) -> int:
    """Run each case twice without writing anything; flag nondeterminism and slowness."""
    cases = load_cases()
    problems = []
    for c in _selected(cases, backend, only):
        t0 = time.perf_counter()
        a = run_case(c, backend)
        dt = time.perf_counter() - t0
        b = run_case(c, backend)
        errs = compare(c.name, a, b, {"rtol": 0.0, "atol": 0.0})
        status = f"raises {a['!raises']}: {str(a.get('!message', ''))[:120]}" if "!raises" in a else f"{len(a)} arrays"
        flag = "NONDETERMINISTIC" if errs else ("SLOW" if dt > 5 else "ok")
        print(f"  {c.name:55s} {dt:6.2f}s  {flag:16s} {status}")
        if errs:
            problems += errs
    print(f"\n{len(problems)} nondeterministic outputs")
    for p_ in problems:
        print("  ✗", p_)
    return 1 if problems else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("record", "check", "selftest"):
        s = sub.add_parser(cmd)
        s.add_argument("--backend", required=True)
        s.add_argument("--only", nargs="*", help="case-name prefixes")
    sub.add_parser("list")
    a = p.parse_args(argv)
    if a.cmd == "list":
        for c in load_cases().values():
            print(c.name, "" if c.backends is None else f"[{', '.join(c.backends)}]")
        return 0
    if a.cmd == "record":
        record(a.backend, a.only)
        return 0
    if a.cmd == "selftest":
        return selftest(a.backend, a.only)
    return check(a.backend, a.only)


if __name__ == "__main__":
    # Run through the importable module: under ``python -m`` this file is
    # ``__main__``, and cases would register into a second, empty CASES.
    from tests.reference import harness as _h

    try:
        sys.exit(_h.main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
