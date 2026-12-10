"""The array namespace of hdrlib: the Array API standard, plus what it lacks.

Every computational function in hdrlib starts with::

    xp = array_namespace(X, init)

and computes with ``xp``. The namespace is the one the data belongs to
(NumPy, PyTorch, CuPy, JAX, or anything else implementing the standard, such
as ``array_api_strict``), wrapped by ``array_api_compat`` so the spellings are
the standard ones everywhere.

The standard deliberately leaves out a few operations this library relies on.
Each lives here, once, with a native fast path on the libraries that have it
and a fallback written only in standard operations, so it runs on any
compliant library -- including ``array_api_strict``, which the tests use to
catch anything non-standard:

==============================================================================
``einsum``         native einsum, after standard type promotion of the operands
``herm``           Hermitian transpose ``conj(X.mT)``
``diag_embed``     ``(..., n) -> (..., n, n)``
``batched_inv``    inverse of a stack; complex inverse on torch-mps via solve
``batched_eigh``   eigh of a stack; chunked on CUDA, vmapped on JAX
``unfold2d``       sliding windows of a ``(T, C, H, W)`` image
``to_complex``     float32 -> complex64, float64 -> complex128
``require_double`` refuse to run a precision-critical computation in float32
``to_scalar``      one explicit device-to-host read of a 0-d array
==============================================================================

See ``docs/docs/array-api.md`` for the rules this module exists to support.
"""

from __future__ import annotations

from typing import Any, Optional, TypeAlias

import array_api_compat as _compat
import array_api_extra as xpx  # noqa: F401  (re-exported: xpx.at, xpx.kron, ...)
from array_api_compat import (  # noqa: F401  (re-exported)
    device,
    is_array_api_obj,
    is_array_api_strict_namespace,
    is_cupy_namespace,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
    size,
)

# The standard defines no runtime array type: any object whose library has a
# compliant namespace is an array. This alias is for annotations only.
Array: TypeAlias = Any

__all__ = [
    "array_namespace",
    "device",
    "xpx",
    "einsum",
    "herm",
    "diag_embed",
    "batched_inv",
    "batched_eigh",
    "unfold2d",
    "to_complex",
    "itemsize",
    "require_double",
    "to_scalar",
]


# ── Namespace ─────────────────────────────────────────────────────────────────


def array_namespace(*arrays):
    """The standard namespace of *arrays*, which must agree on library and device.

    ``None`` and Python scalars are ignored, so optional arguments can be
    passed as they are. Arrays from different libraries, or on different
    devices, raise ``TypeError``: hdrlib never converts behind the caller's
    back -- see :mod:`hdrlib.core.devices` for explicit placement.
    """
    arrays = [a for a in arrays if a is not None and not isinstance(a, (bool, int, float, complex))]
    if not arrays:
        raise TypeError("array_namespace() needs at least one array")
    try:
        xp = _compat.array_namespace(*arrays)
    except TypeError as e:
        kinds = sorted({type(a).__module__.split(".")[0] + "." + type(a).__name__ for a in arrays})
        raise TypeError(
            f"arrays from different libraries were mixed: {', '.join(kinds)}. "
            "Move them to one device first with hdrlib.core.devices.to_device."
        ) from e
    if len(arrays) > 1:
        devices = {str(device(a)) for a in arrays}
        if len(devices) > 1:
            raise TypeError(
                f"arrays on different devices were mixed: {sorted(devices)}. "
                "Move them to one device first with hdrlib.core.devices.to_device."
            )
    return xp


# ── einsum ────────────────────────────────────────────────────────────────────


def einsum(subscripts: str, *operands):
    """Einstein summation on any array-API library.

    The operands are first promoted to their common dtype with the standard's
    ``result_type``, so a real and a complex operand combine as they would
    with ``*`` -- torch's native einsum would otherwise refuse the mix.

    NumPy, PyTorch, CuPy and JAX use their native einsum. Other libraries get
    :func:`_einsum_fallback`, written in standard operations only: correct,
    but it materialises the full broadcast product, so it is meant for
    testing (``array_api_strict``), not for large contractions.
    """
    xp = array_namespace(*operands)
    dt = xp.result_type(*operands)
    operands = tuple(op if op.dtype == dt else xp.astype(op, dt) for op in operands)
    native = getattr(xp, "einsum", None)
    if native is not None and not is_array_api_strict_namespace(xp):
        return native(subscripts, *operands)
    return _einsum_fallback(xp, subscripts, *operands)


def _parse_einsum(subscripts: str, shapes) -> tuple[list[list[str]], list[str]]:
    """Expand ellipses into explicit labels; return per-operand and output labels."""
    s = subscripts.replace(" ", "")
    if "->" in s:
        lhs, out = s.split("->")
    else:
        lhs, out = s, None
    terms = lhs.split(",")
    if len(terms) != len(shapes):
        raise ValueError(f"einsum: {len(terms)} terms for {len(shapes)} operands")

    # Ellipsis dims are aligned from the right across operands (broadcasting).
    n_ell = 0
    for t, shp in zip(terms, shapes):
        if "..." in t:
            n_ell = max(n_ell, len(shp) - (len(t) - 3))
    ell = [f"…{i}" for i in range(n_ell)]  # labels that cannot clash with letters

    labels = []
    for t, shp in zip(terms, shapes):
        if "..." in t:
            k = len(shp) - (len(t) - 3)
            pre, post = t.split("...")
            labels.append(list(pre) + ell[n_ell - k :] + list(post))
        else:
            if len(t) != len(shp):
                raise ValueError(f"einsum: term {t!r} does not match an operand of ndim {len(shp)}")
            labels.append(list(t))

    if out is None:
        # Implicit mode: ellipsis first, then letters appearing once, sorted.
        counts: dict[str, int] = {}
        for lab in labels:
            for c in lab:
                counts[c] = counts.get(c, 0) + 1
        letters = sorted(c for c, n in counts.items() if n == 1 and not c.startswith("…"))
        out_labels = (ell if n_ell else []) + letters
    elif "..." in out:
        pre, post = out.split("...")
        out_labels = list(pre) + ell + list(post)
    else:
        out_labels = list(out)
    return labels, out_labels


def _einsum_fallback(xp, subscripts: str, *operands):
    """einsum in standard operations only, for libraries without a native one.

    Supported: the string form with explicit (``->``) or implicit output,
    ellipses (broadcast from the right, as in NumPy), and repeated labels
    within an operand (diagonals, traces). Not supported: NumPy's sublist
    form ``einsum(a, [0, 1], b, [1, 2])`` and the ``optimize`` argument.

    Method: give every operand the same axis order (output labels first, then
    summed ones), with size-1 axes for labels it lacks; multiply them with
    broadcasting; sum over the summed labels. Memory is the size of the full
    product, which is fine for tests and wrong for real data -- hence native
    einsum everywhere it exists.

    Tested against ``numpy.einsum`` in ``tests/test_xp.py``: a new pattern
    used in hdrlib should be added to ``EINSUM_CASES`` there.
    """
    labels, out_labels = _parse_einsum(subscripts, [op.shape for op in operands])

    # Resolve repeated labels inside one operand (a diagonal, as in "ii->i").
    ops = []
    for op, lab in zip(operands, labels):
        lab = list(lab)
        while len(set(lab)) < len(lab):
            c = next(c for c in lab if lab.count(c) > 1)
            i, j = [k for k, d in enumerate(lab) if d == c][:2]
            rest = [k for k in range(len(lab)) if k not in (i, j)]
            op = xp.linalg.diagonal(xp.permute_dims(op, (*rest, i, j)))
            lab = [lab[k] for k in rest] + [c]
        ops.append((op, lab))

    # Align every operand on one global label order and multiply with broadcasting.
    order = list(out_labels)
    for _, lab in ops:
        order += [c for c in lab if c not in order]
    sizes: dict[str, int] = {}
    for op, lab in ops:
        for c, n in zip(lab, op.shape):
            if n != 1:
                sizes[c] = n
    prod = None
    for op, lab in ops:
        present = [c for c in order if c in lab]
        op = xp.permute_dims(op, tuple(lab.index(c) for c in present))
        op = xp.reshape(op, tuple(op.shape[present.index(c)] if c in lab else 1 for c in order))
        prod = op if prod is None else prod * op
    contracted = tuple(range(len(out_labels), len(order)))
    if contracted:
        prod = xp.sum(prod, axis=contracted)
    # Labels absent from every operand's non-unit dims still need their size.
    target = tuple(sizes.get(c, 1) for c in out_labels)
    if tuple(prod.shape) != target:
        prod = xp.broadcast_to(prod, target)
    return prod


# ── Small linear-algebra helpers ──────────────────────────────────────────────


def herm(X):
    """Hermitian (conjugate) transpose of the last two axes."""
    xp = array_namespace(X)
    return xp.conj(X.mT) if xp.isdtype(X.dtype, "complex floating") else X.mT


def diag_embed(v):
    """Embed ``(..., n)`` vectors as ``(..., n, n)`` diagonal matrices."""
    xp = array_namespace(v)
    n = v.shape[-1]
    return v[..., None, :] * xp.eye(n, dtype=v.dtype, device=device(v))


def batched_inv(X):
    """Inverse of a stack of square matrices ``(..., n, n)``.

    torch-mps has complex ``solve`` but no complex ``inv`` (torch 2.15): there
    the inverse is ``solve(X, I)``, the same LU factorisation underneath.
    """
    xp = array_namespace(X)
    if (
        is_torch_namespace(xp)
        and X.device.type == "mps"
        and xp.isdtype(X.dtype, "complex floating")
    ):
        eye = xp.eye(X.shape[-1], dtype=X.dtype, device=X.device)
        return xp.linalg.solve(X, xp.broadcast_to(eye, X.shape))
    return xp.linalg.inv(X)


def batched_hpd_mask(X, rtol_factor: float = 100.0):
    """Which matrices of a stack ``(..., n, n)`` are safely invertible HPD.

    Never raises. A matrix passes when all its entries are finite and it is
    numerically positive definite with condition number below
    ``1 / (rtol_factor * eps)``. Non-finite matrices are swapped for the
    identity before any factorisation, since cuSOLVER's ``eigh`` raises on
    them. On torch (CUDA, CPU) the test is ``cholesky_ex``, which reports a
    failed factorisation instead of raising; elsewhere it uses the eigenvalues.
    """
    xp = array_namespace(X)
    finite = xp.all(xp.all(xp.isfinite(X), axis=-1), axis=-1)
    eye = xp.eye(X.shape[-1], dtype=X.dtype, device=device(X))
    Xs = xp.where(finite[..., None, None], X, xp.broadcast_to(eye, X.shape))
    Xs = (Xs + xp.conj(xp.matrix_transpose(Xs))) / 2
    if is_torch_namespace(xp) and Xs.device.type != "mps":
        import torch

        L, info = torch.linalg.cholesky_ex(Xs)
        d = torch.real(torch.diagonal(L, dim1=-2, dim2=-1)) ** 2
        eps = torch.finfo(d.dtype).eps
        ok = (info == 0) & torch.isfinite(d).all(-1)
        d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
        # diag(L)^2 brackets the eigenvalues loosely; enough to catch rank loss
        return finite & ok & (d.amin(-1) > rtol_factor * eps * d.amax(-1))
    ev = xp.real(batched_eigh(Xs)[0])
    eps = xp.finfo(ev.dtype).eps
    return finite & (xp.min(ev, axis=-1) > rtol_factor * eps * xp.max(xp.abs(ev), axis=-1))


def batched_eigh(X, max_batch_size: int = 16000):
    """Eigendecomposition of a stack of Hermitian matrices ``(..., n, n)``.

    * JAX: ``vmap`` over the batch dimensions.
    * CUDA (torch or CuPy): stacks larger than *max_batch_size* are processed
      in chunks, to stay within cuSOLVER's batch limits.
    * Everything else: one ``linalg.eigh`` call.
    """
    xp = array_namespace(X)
    if is_jax_namespace(xp):
        import jax

        fn = xp.linalg.eigh
        for _ in range(X.ndim - 2):
            fn = jax.vmap(fn)
        return fn(X)

    on_cuda = is_cupy_namespace(xp) or (is_torch_namespace(xp) and X.device.type == "cuda")
    batch_shape = tuple(X.shape[:-2])
    n_mat = 1
    for d in batch_shape:
        n_mat *= d
    if on_cuda and n_mat > max_batch_size:
        n = X.shape[-1]
        flat = xp.reshape(X, (n_mat, n, n))
        vals, vecs = [], []
        for i in range(0, n_mat, max_batch_size):
            ev, evec = xp.linalg.eigh(flat[i : i + max_batch_size])
            vals.append(ev)
            vecs.append(evec)
        return (
            xp.reshape(xp.concat(vals, axis=0), batch_shape + (n,)),
            xp.reshape(xp.concat(vecs, axis=0), X.shape),
        )
    return xp.linalg.eigh(X)


# ── Images ────────────────────────────────────────────────────────────────────


def unfold2d(x, kernel_size: int, stride: int = 1):
    """Sliding windows of an image time series.

    Input ``(T, C, H, W)``; output ``(n_windows, T, kernel_size**2, C)`` with
    windows in row-major order and pixels within a window in row-major order
    (the layout of ``torch.nn.functional.unfold``).

    torch uses ``F.unfold``, NumPy and CuPy ``sliding_window_view``; any other
    library (JAX included) stacks strided slices, which only uses standard
    indexing.
    """
    xp = array_namespace(x)
    k = kernel_size
    T, C, H, W = x.shape
    out_h = (H - k) // stride + 1
    out_w = (W - k) // stride + 1

    if is_torch_namespace(xp):
        import torch.nn.functional as F

        p = F.unfold(x, kernel_size=k, stride=stride)  # (T, C*k², L)
        return p.view(T, C, k * k, -1).permute(3, 0, 2, 1).contiguous()

    if is_numpy_namespace(xp) or is_cupy_namespace(xp):
        lib = __import__("cupy" if is_cupy_namespace(xp) else "numpy")
        p = lib.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))
        p = p[:, :, ::stride, ::stride]  # (T, C, out_h, out_w, k, k)
        return p.transpose(2, 3, 0, 4, 5, 1).reshape(out_h * out_w, T, k * k, C).copy()

    span_h, span_w = stride * (out_h - 1) + 1, stride * (out_w - 1) + 1
    patches = [
        x[:, :, i : i + span_h : stride, j : j + span_w : stride]
        for i in range(k)
        for j in range(k)
    ]  # k² arrays of (T, C, out_h, out_w)
    p = xp.stack(patches, axis=2)  # (T, C, k², out_h, out_w)
    p = xp.permute_dims(p, (3, 4, 0, 2, 1))  # (out_h, out_w, T, k², C)
    return xp.reshape(p, (out_h * out_w, T, k * k, C))


# ── Dtypes and precision ──────────────────────────────────────────────────────


def to_complex(x):
    """Promote a real array to the complex dtype of the same precision."""
    xp = array_namespace(x)
    if xp.isdtype(x.dtype, "complex floating"):
        return x
    return xp.astype(x, xp.complex64 if x.dtype == xp.float32 else xp.complex128)


def itemsize(x_or_dtype, xp=None) -> int:
    """Bytes per element of an array, or of a dtype of namespace *xp*."""
    if xp is None:
        xp = array_namespace(x_or_dtype)
        dtype = x_or_dtype.dtype
    else:
        dtype = x_or_dtype
    if xp.isdtype(dtype, "bool"):
        return 1
    if xp.isdtype(dtype, "integral"):
        return xp.iinfo(dtype).bits // 8
    # finfo of a complex dtype describes its real component.
    bits = xp.finfo(dtype).bits
    return (2 if xp.isdtype(dtype, "complex floating") else 1) * bits // 8


def require_double(x, what: str, reason: Optional[str] = None) -> None:
    """Refuse to run in single precision.

    float64 is available on numpy, torch-cpu, torch-cuda and CuPy, absent on
    Metal, and off by default on JAX. A computation that is wrong in float32
    says so here rather than silently upcasting.

    Raises
    ------
    TypeError
        If *x* is not 64-bit (float64 or complex128).
    """
    xp = array_namespace(x)
    if x.dtype in (xp.float64, xp.complex128):
        return
    explanation = reason or (
        "The eigenvalues of a small covariance are not resolved in single "
        "precision, and this computation takes their logarithm."
    )
    raise TypeError(
        f"{what} needs float64, got {x.dtype}. {explanation} On Apple silicon "
        "use torch-cpu rather than torch-mps; on JAX enable jax_enable_x64."
    )


def to_scalar(x) -> float | complex | int | bool:
    """Read a 0-d array (or Python number) as a Python scalar: one explicit host sync."""
    if isinstance(x, (bool, int, float, complex)):
        return x
    return x.item() if hasattr(x, "item") else float(x)
