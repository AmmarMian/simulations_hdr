"""Tests for hdrlib.core.xp: the standard namespace and its documented extensions."""

import array_api_strict as xs
import numpy as np
import pytest
import torch

from hdrlib.core import xp as X
from hdrlib.core.devices import to_device, to_numpy
from tests.conftest import ALL_BACKEND_PARAMS

RNG = np.random.default_rng(0)


def crand(*shape):
    return RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)


# ── array_namespace ──────────────────────────────────────────────────────────


def test_namespace_ignores_none_and_scalars():
    a = np.ones(3)
    assert X.is_numpy_namespace(X.array_namespace(a, None, 2.0))


def test_namespace_refuses_mixed_libraries():
    with pytest.raises(TypeError, match="different libraries"):
        X.array_namespace(np.ones(3), torch.ones(3))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device")
def test_namespace_refuses_mixed_devices():
    with pytest.raises(TypeError, match="different devices"):
        X.array_namespace(torch.ones(3), torch.ones(3, device="mps"))


# ── einsum: fallback (standard ops only) against numpy's native einsum ────────

EINSUM_CASES = [
    ("ij,jk->ik", [(3, 4), (4, 5)]),
    ("...ij,...jk->...ik", [(2, 3, 4, 4), (2, 3, 4, 4)]),
    ("...ij,...jk->...ik", [(3, 4, 4), (2, 3, 4, 4)]),  # ellipsis broadcasting
    ("...ij,jk->...ik", [(2, 3, 4), (4, 2)]),
    ("...i,...ij,...j->...", [(5, 3), (5, 3, 3), (5, 3)]),  # quadratic forms
    ("nti,ntj->tij", [(6, 2, 3), (6, 2, 3)]),  # SCM over samples
    ("ii->i", [(4, 4)]),
    ("ii", [(4, 4)]),  # implicit trace
    ("...ii->...", [(2, 4, 4)]),
    ("ij->ji", [(3, 5)]),
    ("ij", [(3, 5)]),  # implicit identity
    ("ji", [(3, 5)]),  # implicit transpose
    ("i,j->ij", [(3,), (4,)]),
    ("...i,...->...i", [(2, 3), (2,)]),
    ("abc,cd,bd->a", [(2, 3, 4), (4, 5), (3, 5)]),
]


@pytest.mark.parametrize("sub,shapes", EINSUM_CASES, ids=[c[0] for c in EINSUM_CASES])
def test_einsum_fallback_matches_numpy(sub, shapes):
    ops = [crand(*s) for s in shapes]
    ref = np.einsum(sub, *ops)
    got = X.einsum(sub, *[xs.asarray(o) for o in ops])  # strict → fallback path
    np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sub,shapes", EINSUM_CASES, ids=[c[0] for c in EINSUM_CASES])
def test_einsum_torch_matches_numpy(sub, shapes):
    ops = [crand(*s) for s in shapes]
    got = X.einsum(sub, *[torch.from_numpy(o) for o in ops])
    np.testing.assert_allclose(got.numpy(), np.einsum(sub, *ops), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lib", ["torch", "strict", "numpy"])
def test_einsum_promotes_real_and_complex(lib):
    """torch's own einsum refuses real x complex; ours promotes like the standard."""
    V = crand(3, 4, 4)
    d = RNG.standard_normal((3, 4))
    conv = {"torch": torch.from_numpy, "strict": xs.asarray, "numpy": np.asarray}[lib]
    got = X.einsum("...ij,...j,...kj->...ik", conv(V), conv(d), conv(V.conj()))
    ref = np.einsum("...ij,...j,...kj->...ik", V, d, V.conj())
    np.testing.assert_allclose(np.asarray(got) if lib != "torch" else got.numpy(), ref, rtol=1e-12)


def test_einsum_refuses_mixed_libraries():
    with pytest.raises(TypeError):
        X.einsum("ij,jk->ik", np.ones((2, 2)), torch.ones(2, 2))


# ── small helpers ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("conv", [np.asarray, torch.from_numpy, xs.asarray], ids=["numpy", "torch", "strict"])
def test_herm_diag_embed_inv(conv):
    A = crand(2, 3, 3) + 3 * np.eye(3)
    v = crand(2, 3)
    np.testing.assert_allclose(np.asarray(X.herm(conv(A))), np.conj(np.swapaxes(A, -1, -2)))
    D = np.asarray(X.diag_embed(conv(v)))
    np.testing.assert_allclose(D, v[..., None] * np.eye(3))
    np.testing.assert_allclose(np.asarray(X.batched_inv(conv(A))), np.linalg.inv(A), rtol=1e-10)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_batched_inv_complex_mps():
    A = (crand(4, 3, 3) + 3 * np.eye(3)).astype(np.complex64)
    got = X.batched_inv(torch.from_numpy(A).to("mps")).cpu().numpy()
    np.testing.assert_allclose(got, np.linalg.inv(A), rtol=1e-4, atol=1e-5)


def test_batched_eigh_matches_numpy():
    A = crand(2, 3, 4, 4)
    A = A @ np.conj(np.swapaxes(A, -1, -2))
    w, _ = X.batched_eigh(torch.from_numpy(A))
    np.testing.assert_allclose(w.numpy(), np.linalg.eigvalsh(A), rtol=1e-10)


@pytest.mark.parametrize("name", ALL_BACKEND_PARAMS)
def test_batched_eigh_chunked_matches_unchunked(name):
    """On CUDA a small max_batch_size forces the chunked path; elsewhere it is ignored."""
    A = crand(2, 7, 4, 4)
    A = A @ np.conj(np.swapaxes(A, -1, -2)) + 4 * np.eye(4)
    x = to_device(A, name)
    w, v = X.batched_eigh(x, max_batch_size=3)
    w_ref, _ = X.batched_eigh(x)
    np.testing.assert_allclose(to_numpy(w), to_numpy(w_ref), rtol=1e-4)
    recon = to_numpy(v) @ (to_numpy(w)[..., None] * np.conj(np.swapaxes(to_numpy(v), -1, -2)))
    np.testing.assert_allclose(recon, A, rtol=1e-3, atol=1e-3)


def test_to_complex_and_itemsize():
    assert X.to_complex(np.ones(2, dtype=np.float32)).dtype == np.complex64
    assert X.to_complex(torch.ones(2, dtype=torch.float64)).dtype == torch.complex128
    assert X.itemsize(np.ones(2, dtype=np.complex128)) == 16
    assert X.itemsize(torch.ones(2, dtype=torch.complex64)) == 8
    assert X.itemsize(xs.ones(2, dtype=xs.float32)) == 4


def test_require_double():
    X.require_double(torch.ones(2, dtype=torch.complex128), "x")
    with pytest.raises(TypeError, match="needs float64"):
        X.require_double(torch.ones(2, dtype=torch.float32), "x")


# ── unfold2d: every path gives the documented layout ──────────────────────────


def _unfold_loop(img, k, stride):
    """(T, C, H, W) -> (n_windows, T, k*k, C), windows in row-major order."""
    T, C, H, W = img.shape
    out = [img[:, :, i:i + k, j:j + k].reshape(T, C, k * k).transpose(0, 2, 1)
           for i in range(0, H - k + 1, stride) for j in range(0, W - k + 1, stride)]
    return np.stack(out)


@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("lib", ["numpy", "torch", "strict"])
def test_unfold2d_matches_loop(lib, stride):
    img = crand(3, 2, 11, 9)
    ref = _unfold_loop(img, 4, stride)
    conv = {"numpy": np.asarray, "torch": torch.from_numpy, "strict": xs.asarray}[lib]
    got = X.unfold2d(conv(img), 4, stride)
    np.testing.assert_array_equal(np.asarray(got) if lib != "torch" else got.numpy(), ref)
