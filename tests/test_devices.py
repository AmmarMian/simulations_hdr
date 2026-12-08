"""Tests for hdrlib.core.devices: placement and RNG must match the legacy backend exactly."""

import numpy as np
import pytest
import torch

from hdrlib.core import backend as legacy
from hdrlib.core import devices as D
from tests.conftest import ALL_BACKEND_PARAMS, XP_BACKEND_PARAMS

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("name", ALL_BACKEND_PARAMS)
def test_to_device_matches_legacy(name):
    for a in (RNG.standard_normal((3, 4)), RNG.standard_normal((2, 3)) + 1j * RNG.standard_normal((2, 3)),
              RNG.standard_normal(5).astype(np.float32)):
        new, old = D.to_device(a, name), legacy.get_data_on_device(a, name)
        assert type(new) is type(old) and str(new.dtype) == str(old.dtype)
        np.testing.assert_array_equal(D.to_numpy(new), legacy.to_numpy(old))
        assert str(D.device_of(new)) == name


@pytest.mark.parametrize("name", ALL_BACKEND_PARAMS)
def test_rng_streams_match_legacy(name):
    np.testing.assert_array_equal(
        D.to_numpy(D.standard_normal((4, 3, 2), name, seed=7)),
        legacy.to_numpy(legacy.sample_standard_normal(4, [3, 2], name, seed=7)),
    )
    np.testing.assert_array_equal(
        D.to_numpy(D.uniform((4, 3), name, seed=7, low=-1.0, high=2.0)),
        legacy.to_numpy(legacy.sample_uniform(4, [3], name, seed=7, low=-1.0, high=2.0)),
    )


def test_device_strings_round_trip():
    for s in D.CHOICES:
        if s == "cupy-cuda":
            assert str(D.Device.from_str(s)) == "cupy"
            continue
        if s.startswith("jax"):
            continue  # constructing pins JAX's default device
        assert str(D.Device.from_str(s)) == s
    with pytest.raises(ValueError):
        D.Device("numpy", "cuda")


def test_to_device_same_device_is_no_copy():
    t = torch.ones(3)
    assert D.to_device(t, "torch-cpu") is t or D.to_device(t, "torch-cpu").data_ptr() == t.data_ptr()


def test_free_memory_is_int_or_none():
    v = D.free_memory_bytes("numpy")
    assert v is None or v > 0
    if torch.backends.mps.is_available():
        assert D.free_memory_bytes("torch-mps") >= 0


@pytest.mark.parametrize("name", XP_BACKEND_PARAMS)
def test_round_trip_every_device(name):
    a = RNG.standard_normal((2, 3)) + 1j * RNG.standard_normal((2, 3))
    x = D.to_device(a, name)
    assert str(D.device_of(x)) == name
    tol = 1e-6 if name == "torch-mps" else 0
    np.testing.assert_allclose(D.to_numpy(x), a, rtol=tol, atol=tol)


def test_strict_rng_is_numpy_stream():
    np.testing.assert_array_equal(
        D.to_numpy(D.standard_normal((3, 2), "array-api-strict", seed=5)),
        np.random.default_rng(5).standard_normal((3, 2)),
    )
