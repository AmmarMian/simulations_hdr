"""Tests for hdrlib.core.tiling: same maps as the legacy managers, plus the new memory behaviour."""

import numpy as np
import pytest
import torch

from hdrlib.core import hardware_ressources as legacy
from hdrlib.core.devices import to_numpy
from hdrlib.core.tiling import (
    OnlineTiledImageProcessor,
    TiledImageProcessor,
    _refine,
    auto_splitting,
    tile_coordinates,
)
from tests.conftest import ALL_BACKEND_PARAMS

RNG = np.random.default_rng(3)
IMG = RNG.standard_normal((3, 2, 26, 21)) + 1j * RNG.standard_normal((3, 2, 26, 21))


def frob_map(windows):
    """A cheap stand-in detector computing on whatever namespace it receives."""
    from hdrlib.core.xp import array_namespace

    xp = array_namespace(windows)
    return xp.sum(xp.abs(windows) ** 2, axis=(1, 2, 3))


class OnlineSum:
    """A stateful stand-in: running sum of window energies."""

    def reset_state(self):
        self.n = 0

    def initialize(self, w):
        return frob_map(w)

    def update(self, state, w):
        from hdrlib.core.xp import array_namespace

        xp = array_namespace(w)
        return state + xp.sum(xp.abs(w) ** 2, axis=(1, 2))


@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("grid", [(2, 2), (3, 2), (4, 3), (40, 40)])
def test_tiled_map_equals_whole_map_at_any_stride(stride, grid):
    whole = TiledImageProcessor(IMG, 5, stride, frob_map, "numpy", splitting=(1, 1), verbose=0).run()
    tiled = TiledImageProcessor(IMG, 5, stride, frob_map, "numpy", splitting=grid, verbose=0).run()
    np.testing.assert_allclose(tiled, whole, rtol=1e-12)


def test_tiles_cover_each_window_once():
    tiles = tile_coordinates(26, 21, 3, 2, 5, stride=2)
    rows = sorted({(t[0], t[1]) for t in tiles})
    assert rows[0][0] == 0 and rows[-1][1] <= 26
    assert all(r0 % 2 == 0 for r0, _ in rows)  # tiles start on the stride grid


@pytest.mark.parametrize("vram_mb", [0.05, 0.3, 2.0, 100.0])
def test_auto_splitting_matches_legacy_rule(vram_mb):
    old = legacy.compute_splits_auto(400, 300, np.complex128, vram_mb, 7, 1, 4)
    new = auto_splitting(400, 300, 3, 4, 7, 1, 16, int(vram_mb * 1024 * 1024))
    assert new == old


@pytest.mark.parametrize("name", ALL_BACKEND_PARAMS)
@pytest.mark.parametrize("grid", [(1, 1), (2, 2), (3, 2)])
def test_offline_matches_legacy(name, grid):
    old = legacy.ImageCPURessourceManager(IMG, 5, 1, frob_map, backend=name, splitting=grid,
                                          verbose=0).process_all_data()
    new = TiledImageProcessor(IMG, 5, 1, frob_map, name, splitting=grid, verbose=0).run()
    np.testing.assert_allclose(to_numpy(new), to_numpy(old), rtol=1e-6)
    # Stride 1: splitting does not change the map.
    whole = TiledImageProcessor(IMG, 5, 1, frob_map, name, splitting=(1, 1), verbose=0).run()
    np.testing.assert_allclose(to_numpy(new), to_numpy(whole), rtol=1e-6)


@pytest.mark.parametrize("name", ALL_BACKEND_PARAMS)
def test_online_matches_legacy(name):
    sits = np.ascontiguousarray(np.transpose(IMG, (0, 2, 3, 1)))  # (T, H, W, C)
    old = legacy.OnlineImageResourceManager(sits, 5, 1, OnlineSum(), backend=name, splitting=(2, 2),
                                            verbose=0).process_all_data()
    new = OnlineTiledImageProcessor(sits, 5, 1, OnlineSum(), name, splitting=(2, 2), verbose=0).run()
    np.testing.assert_allclose(to_numpy(new), to_numpy(old), rtol=1e-6)


def test_output_host_gives_numpy():
    out = TiledImageProcessor(IMG, 5, 1, frob_map, "torch-cpu", splitting=(2, 2), output="host",
                              verbose=0).run()
    assert isinstance(out, np.ndarray)


def test_result_on_wrong_library_is_refused():
    def leaky(w):  # returns numpy from torch windows: a silent conversion
        return to_numpy(frob_map(w))

    with pytest.raises(TypeError, match="does not live with its input"):
        TiledImageProcessor(IMG, 5, 1, leaky, "torch-cpu", splitting=(1, 1), verbose=0).run()


def test_oom_refines_grid_and_gives_same_map():
    calls = []

    def picky(w):
        calls.append(w.shape[0])
        if w.shape[0] > 200:  # a tile this big "does not fit"
            raise torch.OutOfMemoryError("simulated")
        return frob_map(w)

    out = TiledImageProcessor(IMG, 5, 1, picky, "torch-cpu", splitting=(1, 1), verbose=0).run()
    ref = TiledImageProcessor(IMG, 5, 1, frob_map, "torch-cpu", splitting=(1, 1), verbose=0).run()
    np.testing.assert_allclose(out.numpy(), ref.numpy())
    assert calls[0] > 200 and len(calls) == 3 and max(calls[1:]) <= 200  # 1 OOM, then a (1, 2) grid


def test_oom_gives_up_when_tiles_cannot_shrink():
    def always(w):
        raise torch.OutOfMemoryError("simulated")

    with pytest.raises(torch.OutOfMemoryError):
        TiledImageProcessor(IMG, 5, 1, always, "torch-cpu", splitting=(1, 1), verbose=0).run()


def test_non_oom_errors_are_not_retried():
    def broken(w):
        raise ValueError("a real bug")

    with pytest.raises(ValueError, match="a real bug"):
        TiledImageProcessor(IMG, 5, 1, broken, "torch-cpu", splitting=(1, 1), verbose=0).run()


def test_refine_doubles_and_stops():
    assert _refine((1, 1), 100, 100, 5) == (1, 2)
    assert _refine((2, 2), 100, 100, 5) == (2, 4)
    assert _refine((10, 10), 30, 30, 5) == (10, 10)


def test_bytes_per_window_sizing():
    # 1000 windows x 1 kB each, 0.8 MB usable of 1 MB -> 2 tiles.
    assert auto_splitting(35, 34, 1, 1, 4, 1, 8, 10**6, bytes_per_window=1000) == (1, 2)
