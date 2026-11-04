# Complex64 on the Apple GPU: torch-mps works (torch >= 2.15), jax-metal still refuses.
#
# The SAR change detectors are checked end to end against torch-cpu on a small
# synthetic complex64 image time series, through the same resource managers
# the real-data scripts use.

import numpy as np
import pytest
import torch

from hdrlib.core.backend import Backend, batched_inv, get_data_on_device, to_numpy

from conftest import CPU_BACKEND_PARAMS, jax_metal_available

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)


def _hpd_stack(batch=16, n=5, dtype=np.complex64, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((batch, n, 3 * n)) + 1j * rng.standard_normal((batch, n, 3 * n))
    return (Z @ Z.conj().swapaxes(-1, -2) / (3 * n)).astype(dtype)


# ── batched_inv ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("backend_name", CPU_BACKEND_PARAMS + [
    pytest.param("torch-mps", marks=requires_mps)])
@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_batched_inv_is_an_inverse(backend_name, dtype):
    S = _hpd_stack()
    if dtype == np.float32:
        S = S.real.astype(np.float32).copy()
        S += 5 * np.eye(S.shape[-1], dtype=np.float32)
    X = get_data_on_device(S, backend_name)
    iX = to_numpy(batched_inv(X))
    assert iX.dtype == S.dtype
    eye = np.broadcast_to(np.eye(S.shape[-1]), S.shape)
    np.testing.assert_allclose(iX @ S, eye, atol=1e-4)


# ── device placement on MPS ───────────────────────────────────────────────────


@requires_mps
@pytest.mark.parametrize("src, expected", [
    (np.float64, torch.float32),
    (np.complex128, torch.complex64),
    (np.complex64, torch.complex64),
])
def test_mps_downcasts_64bit_types(src, expected):
    x = np.ones((3, 3), dtype=src)
    for data in (x, torch.from_numpy(x)):  # from numpy and from a CPU tensor
        t = get_data_on_device(data, "torch-mps")
        assert t.device.type == "mps"
        assert t.dtype == expected


@pytest.mark.skipif(not jax_metal_available(), reason="jax-metal not available")
def test_jax_metal_still_rejects_complex():
    with pytest.raises(TypeError, match="does not support complex"):
        get_data_on_device(np.ones((2, 2), dtype=np.complex64), "jax-metal")


# ── SAR detectors: torch-mps against torch-cpu ────────────────────────────────


def _sits(T=3, H=12, W=12, p=3, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, H, W, p)) + 1j * rng.standard_normal((T, H, W, p))
    x[1:, 4:8, 4:8] *= 3.0  # a change, so the maps are not flat noise
    return x.astype(np.complex64)


def _run_offline(make_detector, backend):
    from hdrlib.core.hardware_ressources import ImageRessourceManager

    data = np.ascontiguousarray(_sits().transpose(0, 3, 1, 2))  # (T, p, H, W)
    manager = ImageRessourceManager(
        data, 5, 1, make_detector(backend).compute, backend=backend,
        splitting=(1, 1), verbose=0,
    )
    return to_numpy(manager.process_all_data())


def _run_online(make_detector, backend):
    from hdrlib.core.hardware_ressources import OnlineImageResourceManager

    manager = OnlineImageResourceManager(
        _sits(), window_size=5, stride=1, detector=make_detector(backend),
        backend=backend, splitting=(1, 1), verbose=0,
    )
    return to_numpy(manager.process_all_data())


def _gaussian(b):
    from hdrlib.sar.detectors import GaussianGLRT
    return GaussianGLRT(b)


def _dcg(b):
    from hdrlib.sar.detectors import DeterministicCompoundGaussianGLRT
    return DeterministicCompoundGaussianGLRT(b, verbosity=False, iter_max=10)


def _kron(b):
    from hdrlib.sar.detectors import ScaleAndShapeKroneckerGLRT
    return ScaleAndShapeKroneckerGLRT(a=3, b=1, backend_name=str(b), iter_max=5,
                                      tol=1e-4, verbosity=False)


def _gaussian_online(b):
    from hdrlib.sar.detectors import OnlineGaussianGLRT
    return OnlineGaussianGLRT(b)


def _dcg_online(b):
    from hdrlib.sar.detection_online import OnlineDCGDetector
    return OnlineDCGDetector(backend_name=str(b), iter_max=5, tol=1e-4)


def _kron_online(b):
    from hdrlib.sar.detection_online import OnlineKroneckerDetector
    return OnlineKroneckerDetector(a=3, b=1, backend_name=str(b), iter_max=5, tol=1e-4)


@requires_mps
@pytest.mark.parametrize("run, make_detector", [
    (_run_offline, _gaussian),
    (_run_offline, _dcg),
    (_run_offline, _kron),
    (_run_online, _gaussian_online),
    (_run_online, _dcg_online),
    (_run_online, _kron_online),
], ids=["gaussian", "dcg", "kronecker", "gaussian-online", "dcg-online", "kronecker-online"])
def test_sar_detector_mps_matches_cpu(run, make_detector):
    ref = run(make_detector, Backend.from_str("torch-cpu"))
    out = run(make_detector, Backend.from_str("torch-mps"))
    assert out.shape == ref.shape
    assert np.isfinite(out).all()
    scale = np.abs(ref).max()
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-4 * scale)


# ── Kronecker MPS path: same numbers as the per-sample code ───────────────────


@requires_mps
def test_kronecker_mps_path_matches_cpu():
    from hdrlib.core.manifolds import KroneckerHermitianPositiveScaledGaussian
    from hdrlib.sar import estimation_kronecker as ek

    a, b, N = 3, 4, 30
    rng = np.random.default_rng(2)
    X = (rng.standard_normal((5, 2, N, a * b))
         + 1j * rng.standard_normal((5, 2, N, a * b))).astype(np.complex64)
    A = _hpd_stack(10, a, seed=3).reshape(5, 2, a, a)
    B = _hpd_stack(10, b, seed=4).reshape(5, 2, b, b)
    tau = rng.uniform(0.5, 2.0, (5, 2, N, 1)).astype(np.float32)

    def run(bn):
        Xd, Ad, Bd, td = (get_data_on_device(v, bn) for v in (X, A, B, tau))
        M = Xd.reshape(*Xd.shape[:-1], a, b).swapaxes(-1, -2)
        step = ek._kronecker_mm_step(M, Ad, Bd, N, a, b, bn)
        quad = ek._kronecker_quadratic_forms(M, batched_inv(Ad), batched_inv(Bd), bn)
        manifold = KroneckerHermitianPositiveScaledGaussian(a, b, N, backend_name=bn)
        grad = ek._rgrad_kronecker_scaled_gaussian(
            Xd, Ad, Bd, td, manifold, manifold.be, a, b, bn)
        return [to_numpy(v) for v in (*step, quad, *grad)]

    names = ["A_new", "B_new", "Q", "r_A", "r_B", "r_tau"]
    for name, ref, out in zip(names, run("torch-cpu"), run("torch-mps")):
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-4 * np.abs(ref).max(),
                                   err_msg=name)
