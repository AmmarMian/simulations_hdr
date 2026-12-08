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
| `test_reference.py` | every case of the reference harness, on every recorded backend |

## Reference harness (`tests/reference/`)

Freezes the outputs of every public entry point, per backend, in
`tests/reference/data/<backend>.npz`. `array-api-strict` is checked against the
numpy references.

```sh
uv run python -m tests.reference.harness check  --backend torch-cpu
uv run python -m tests.reference.harness record --backend torch-cpu [--only prefix.]
uv run python -m tests.reference.harness selftest --backend numpy   # determinism and speed
```

The numpy, torch-cpu and torch-mps references are recorded on macOS (Apple
Accelerate); the CUDA, CuPy and JAX ones on Linux. On Linux, a handful of numpy
and torch-cpu cases differ from the macOS references: iterations that stop near
a flat optimum (RMT Fréchet means, Euclidean Tyler minimiser, adaptive Tyler)
round differently with OpenBLAS, and torch's CPU samplers differ. This predates
the Array API migration (the old code fails the same cases there).

A change that moves a reference is a numerical change: re-record only the cases
concerned (`--only`), deliberately, and say so in the commit message.

`tests/reference/replay_figures.py` re-runs the dissertation figures from their
`prov.json` and compares their data array by array (`run`, `compare`).
