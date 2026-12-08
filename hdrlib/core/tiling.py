"""Process images larger than device memory, tile by tile.

A detector that works on sliding windows needs, for an ``H x W`` image,
``(H-k+1)(W-k+1)`` windows of ``k² x C`` pixels per date: one or two orders of
magnitude more memory than the image itself. The tiling processors cut the
image into overlapping tiles, move one tile at a time to the device, unfold
it, apply the detector, and stitch the maps. Tiles are cut in the grid of window
positions, so the stitched map is the map of the whole image, at any stride.

This is one of the *edges* of hdrlib: it chooses where data goes. The function
it calls does not -- it receives windows already on the device and must return
its map on that same device (checked, never converted).

Memory is handled explicitly, because nothing else in the stack does it:

* ``splitting="auto"`` sizes the grid from the device's free memory
  (:func:`hdrlib.core.devices.free_memory_bytes`) and, if given, the
  processing cost per window (``bytes_per_window``) -- the windows are usually
  not the largest allocation, the per-window covariances are.
* Each tile's temporaries are released before the next is created, so peak
  memory is one tile's worth, not two.
* An out-of-memory error on a tile refines the grid and starts over
  (``max_retries`` times). Tiles are deterministic, so the result is the same.
* ``output="host"`` stitches on the CPU, for maps too large to keep on the GPU.
"""

from __future__ import annotations

import logging
from math import ceil, sqrt
from typing import Any, Callable, Literal, Optional, Union

from .devices import Device, DeviceLike, empty_cache, free_memory_bytes, is_oom, to_device, to_numpy
from .xp import array_namespace, device, itemsize, unfold2d

logger = logging.getLogger(__name__)

Splitting = Union[Literal["auto"], tuple[int, int]]

# Share of free memory the unfolded windows of one tile may take when the
# processing cost is unknown. The rest is headroom for what the detector
# allocates. (The value the managers have always used.)
_WINDOWS_SHARE = 0.2
# Share of free memory one tile may take when bytes_per_window is given:
# the estimate then covers the detector's own allocations.
_TILE_SHARE = 0.8


# ── Grid ──────────────────────────────────────────────────────────────────────


def _split_axis(length: int, n_parts: int, window_size: int, stride: int):
    """Pixel ranges of *n_parts* tiles along one axis, cut in the output grid.

    The ``n_out`` window positions of the axis are divided into contiguous
    chunks; a chunk of positions ``[o0, o1)`` needs pixels
    ``[o0*stride, (o1-1)*stride + window_size)``. Every window of the whole
    image is then a window of exactly one tile, at its usual place, for any
    stride.
    """
    n_out = (length - window_size) // stride + 1
    n_parts = max(1, min(n_parts, n_out))
    base, extra = divmod(n_out, n_parts)
    ranges, o0 = [], 0
    for i in range(n_parts):
        o1 = o0 + base + (1 if i < extra else 0)
        ranges.append((o0 * stride, (o1 - 1) * stride + window_size))
        o0 = o1
    return ranges


def tile_coordinates(height: int, width: int, n_rows: int, n_cols: int, window_size: int,
                     stride: int = 1):
    """Overlapping tiles ``(row_min, row_max, col_min, col_max)``, row-major.

    Tiles are cut in the grid of window positions, not in pixels, so the
    stitched map equals the map of the whole image at any stride.

    (The managers this replaces cut in pixels with a half-window overlap,
    which is exact at stride 1 only: at stride 2 or more, tiles started off the
    stride grid and the stitched map differed from the whole-image map.)
    """
    rows = _split_axis(height, n_rows, window_size, stride)
    cols = _split_axis(width, n_cols, window_size, stride)
    return [(r0, r1, c0, c1) for r0, r1 in rows for c0, c1 in cols]


def _grid_from_count(n_splits: int) -> tuple[int, int]:
    n_rows = max(int(sqrt(n_splits)), 1)
    n_cols = n_splits // n_rows + (1 if n_splits % n_rows else 0)
    return n_rows, n_cols


def auto_splitting(
    height: int,
    width: int,
    n_dates: int,
    n_channels: int,
    window_size: int,
    stride: int,
    bytes_per_pixel: int,
    memory_bytes: Optional[int],
    bytes_per_window: Optional[int] = None,
) -> tuple[int, int]:
    """Grid ``(n_rows, n_cols)`` such that one tile fits in *memory_bytes*.

    Without *bytes_per_window*, the unfolded windows of one date of a tile
    may take 20 % of the memory (the rule the managers have always used).
    With it, the whole per-window cost may take 80 %. Unknown memory
    (``None``) means no splitting.
    """
    if memory_bytes is None:
        return (1, 1)
    n_windows = ((height - window_size) // stride + 1) * ((width - window_size) // stride + 1)
    if bytes_per_window is None:
        budget = memory_bytes * _WINDOWS_SHARE / bytes_per_pixel
        needed = n_windows * n_channels * window_size * window_size
        n_splits = int(needed / budget) + 1
    else:
        n_splits = max(ceil(n_windows * bytes_per_window / (memory_bytes * _TILE_SHARE)), 1)
    return _grid_from_count(n_splits)


def _refine(grid: tuple[int, int], height: int, width: int, window_size: int) -> tuple[int, int]:
    """About twice as many tiles, or the same grid if a tile would be smaller than a window."""
    new = _grid_from_count(2 * grid[0] * grid[1])
    if height // new[0] < window_size or width // new[1] < window_size:
        return grid
    return new


# ── Shared tile loop ──────────────────────────────────────────────────────────


class _TiledBase:
    def __init__(
        self,
        image,
        window_size: int,
        stride: int,
        device: DeviceLike,
        splitting: Splitting,
        memory_bytes: Optional[int],
        bytes_per_window: Optional[int],
        output: Literal["device", "host"],
        max_retries: int,
        verbose: int,
        layout: str,
    ):
        if image.ndim != 4:
            raise ValueError(f"image must be 4-D {layout}, got shape {tuple(image.shape)}")
        if output not in ("device", "host"):
            raise ValueError(f"output must be 'device' or 'host', got {output!r}")
        self.image = image
        self.window_size = window_size
        self.stride = stride
        self.device = Device.from_str(device)
        self.output = output
        self.max_retries = max_retries
        self.verbose = verbose
        self.bytes_per_window = bytes_per_window
        self.memory_bytes = memory_bytes
        self._requested = splitting

    # Subclasses provide the geometry of their layout.
    n_dates: int
    n_channels: int
    height: int
    width: int

    def _bytes_per_pixel(self) -> int:
        # The tile is placed with to_device, which may narrow precision (MPS):
        # size it as it will be on the device.
        probe = to_device(self.image[:1, :1, :1, :1], self.device)
        return itemsize(probe)

    @property
    def grid(self) -> tuple[int, int]:
        if self._requested != "auto":
            return tuple(self._requested)
        memory = self.memory_bytes if self.memory_bytes is not None else free_memory_bytes(self.device)
        return auto_splitting(
            self.height, self.width, self.n_dates, self.n_channels, self.window_size,
            self.stride, self._bytes_per_pixel(), memory, self.bytes_per_window,
        )

    def _out_shape(self, r0, r1, c0, c1, result):
        out_h = (r1 - r0 - self.window_size) // self.stride + 1
        out_w = (c1 - c0 - self.window_size) // self.stride + 1
        return (out_h, out_w) + tuple(result.shape[1:])

    def _check(self, result, windows, who: str):
        try:
            array_namespace(result, windows)
        except TypeError as e:
            raise TypeError(
                f"{who} returned an array that does not live with its input windows "
                f"(input on {device(windows)}). It must compute where its inputs are; "
                "hdrlib does not convert results."
            ) from e

    def _release(self):
        if self.device.is_gpu:
            empty_cache(self.device)

    def _stitch(self, rows):
        if self.output == "host":
            import numpy as np

            return np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)
        xp = array_namespace(rows[0][0])
        return xp.concat([xp.concat(r, axis=1) for r in rows], axis=0)

    def _place_result(self, res):
        return to_numpy(res) if self.output == "host" else res

    def run(self, *args: Any, **kwargs: Any):
        """Process every tile and return the stitched map.

        On an out-of-memory error the grid is refined and the whole image is
        processed again, at most ``max_retries`` times.
        """
        grid = self.grid
        for attempt in range(self.max_retries + 1):
            try:
                return self._run_grid(grid, *args, **kwargs)
            except BaseException as e:  # noqa: BLE001 — re-raised unless it is an OOM
                if not is_oom(e, self.device) or attempt == self.max_retries:
                    raise
                self._release()
                finer = _refine(grid, self.height, self.width, self.window_size)
                if finer == grid:
                    raise
                logger.warning("Out of memory with a %s grid on %s; retrying with %s.",
                               grid, self.device, finer)
                grid = finer

    def _run_grid(self, grid, *args, **kwargs):
        tiles = tile_coordinates(self.height, self.width, *grid, self.window_size, self.stride)
        n_rows = len({t[:2] for t in tiles})
        n_cols = len(tiles) // n_rows
        rows_range = range(n_rows)
        if self.verbose:
            from rich.progress import track

            logger.info("Processing %d tiles (%dx%d) on %s", len(tiles), n_rows, n_cols, self.device)
            rows_range = track(rows_range, description="Processing rows")
        rows = []
        for r in rows_range:
            rows.append([self._process_tile(tiles[r * n_cols + c], *args, **kwargs)
                         for c in range(n_cols)])
        return self._stitch(rows)


# ── Offline ───────────────────────────────────────────────────────────────────


class TiledImageProcessor(_TiledBase):
    """Apply a sliding-window function to an image time series, tile by tile.

    Parameters
    ----------
    image : array, shape (n_dates, n_channels, height, width)
        Usually a host (NumPy) array or memmap; tiles are moved to *device* one
        at a time. An image already on *device* also works.
    window_size, stride : int
        Sliding-window geometry.
    fn : callable
        ``fn(windows, *args, **kwargs) -> map``. *windows* has shape
        ``(n_windows, n_dates, window_size**2, n_channels)`` and lives on
        *device*; the result has ``n_windows`` as its first axis and must live
        on the same device. Typically a detector's bound ``compute``.
    device : str or Device
        Where to compute (``"torch-cuda"``, ``"numpy"``...).
    splitting : "auto" or (n_rows, n_cols)
        Tile grid. ``"auto"`` sizes it from free memory; when that is unknown
        (CPU on macOS), no splitting.
    memory_bytes : int, optional
        Memory to plan for instead of querying the device.
    bytes_per_window : int, optional
        Peak bytes *fn* allocates per window. Makes ``"auto"`` accurate.
    output : "device" or "host"
        Where the stitched map is assembled.
    max_retries : int
        Grid refinements allowed after an out-of-memory error.
    """

    def __init__(
        self,
        image,
        window_size: int,
        stride: int,
        fn: Callable,
        device: DeviceLike,
        splitting: Splitting = "auto",
        memory_bytes: Optional[int] = None,
        bytes_per_window: Optional[int] = None,
        output: Literal["device", "host"] = "device",
        max_retries: int = 3,
        verbose: int = 1,
    ):
        super().__init__(image, window_size, stride, device, splitting, memory_bytes,
                         bytes_per_window, output, max_retries, verbose,
                         "(n_dates, n_channels, height, width)")
        self.fn = fn
        self.n_dates, self.n_channels, self.height, self.width = image.shape

    def _process_tile(self, tile, *args, **kwargs):
        r0, r1, c0, c1 = tile
        x = to_device(self.image[..., r0:r1, c0:c1], self.device)
        windows = unfold2d(x, self.window_size, self.stride)
        del x
        self._release()
        res = self.fn(windows, *args, **kwargs)
        self._check(res, windows, getattr(self.fn, "__qualname__", repr(self.fn)))
        del windows
        self._release()
        xp = array_namespace(res)
        res = xp.reshape(res, self._out_shape(r0, r1, c0, c1, res))
        return self._place_result(res)


# ── Online ────────────────────────────────────────────────────────────────────


class OnlineTiledImageProcessor(_TiledBase):
    """Stream an image time series through a stateful detector, tile by tile.

    For each tile: ``detector.reset_state()``, ``detector.initialize`` on the
    first two dates, then ``detector.update`` for each following date. Only
    the dates in use are read from *image*, so a NumPy memmap of a long series
    never has to fit in memory.

    Parameters
    ----------
    image : array, shape (n_dates, height, width, n_channels)
        Host array or memmap (note the channels-last layout of stored series).
    detector : object
        With ``reset_state()``, ``initialize(windows)`` taking
        ``(n_windows, 2, k², C)`` and ``update(state, windows)`` taking
        ``(n_windows, k², C)``; both return the current map.

    Notes
    -----
    The other parameters are those of :class:`TiledImageProcessor`.
    """

    def __init__(
        self,
        image,
        window_size: int,
        stride: int,
        detector,
        device: DeviceLike,
        splitting: Splitting = "auto",
        memory_bytes: Optional[int] = None,
        bytes_per_window: Optional[int] = None,
        output: Literal["device", "host"] = "device",
        max_retries: int = 3,
        verbose: int = 1,
    ):
        super().__init__(image, window_size, stride, device, splitting, memory_bytes,
                         bytes_per_window, output, max_retries, verbose,
                         "(n_dates, height, width, n_channels)")
        self.detector = detector
        self.n_dates, self.height, self.width, self.n_channels = image.shape

    def _windows(self, t0, t1, tile):
        r0, r1, c0, c1 = tile
        x = to_device(self.image[t0:t1, r0:r1, c0:c1, :], self.device)
        xp = array_namespace(x)
        x = xp.permute_dims(x, (0, 3, 1, 2))  # (t, C, h, w)
        w = unfold2d(x, self.window_size, self.stride)
        del x
        return w

    def _process_tile(self, tile, *args, **kwargs):
        r0, r1, c0, c1 = tile
        who = type(self.detector).__qualname__
        self.detector.reset_state()
        windows = self._windows(0, 2, tile)
        res = self.detector.initialize(windows)
        self._check(res, windows, f"{who}.initialize")
        del windows
        self._release()
        for t in range(2, self.n_dates):
            windows = self._windows(t, t + 1, tile)[:, 0, :, :]
            res = self.detector.update(res, windows)
            self._check(res, windows, f"{who}.update")
            del windows
            self._release()
        xp = array_namespace(res)
        res = xp.reshape(res, self._out_shape(r0, r1, c0, c1, res))
        return self._place_result(res)
