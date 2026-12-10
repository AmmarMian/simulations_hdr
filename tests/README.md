# Tests

```sh
uv run pytest tests/ -q
```

Backends that are not installed skip themselves. Parametrize over
`XP_BACKEND_PARAMS` (`tests/conftest.py`): every available backend plus
`array-api-strict`, a minimal implementation of the Array API standard that
rejects anything outside it. Build inputs with NumPy, place them with
`hdrlib.core.devices.to_device`, compare with `to_numpy`.

## Layout

| File | Covers |
|---|---|
| `test_xp.py` | `hdrlib.core.xp`: `array_namespace`, `einsum` (native and standard fallback), `batched_eigh` / `batched_inv`, `unfold2d` |
| `test_devices.py` | `hdrlib.core.devices`: placement, MPS narrowing, RNG, memory queries |
| `test_tiling.py` | `hdrlib.core.tiling`: tiled map = whole map at any stride, auto grids, OOM retry |
| `test_estimators.py`, `test_manifolds.py`, `test_riemannian_minimisers.py` | core estimation and geometry |
| `test_detection.py`, `test_batch_independence.py`, `test_mps_complex.py` | detectors, batching, complex64 on Apple GPU |
| `test_rmt.py`, `test_clustering.py`, `test_sonar.py` | learning and sonar |
