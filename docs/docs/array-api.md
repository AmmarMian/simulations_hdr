# Writing array-API code in hdrlib

`hdrlib` follows the [Python Array API standard](https://data-apis.org/array-api/latest/):
a function receives arrays, asks them which library they belong to, and computes with that
library. The same code runs on NumPy, PyTorch, CuPy and JAX, on CPU, CUDA or Apple
silicon, and is tested against
[`array-api-strict`](https://data-apis.org/array-api-strict/), a deliberately minimal
implementation that rejects anything outside the standard.

This page is the set of rules. It is short on purpose: if you follow it, your code works
everywhere the rest of `hdrlib` does.

## 1. Get the namespace from the data

```python
from hdrlib.core.xp import array_namespace

def scm(X):
    xp = array_namespace(X)
    return X.mT @ xp.conj(X) / X.shape[-2]   # wrong order on purpose? see §3
```

* Call `array_namespace(*arrays)` with **every array argument** the function computes with,
  including optional ones (`init`, `weights`). It raises if they come from different
  libraries or devices. That is the point: `hdrlib` never converts behind your back.
* Never accept a `backend`, `backend_name` or `xp` argument in a computational function.
  The data already says where it lives.
* Classes (estimators, detectors, manifolds) resolve `xp` in the method that receives the
  data, not in `__init__`. An estimator object is not tied to a device.
* Python scalars mix freely with arrays (`2.0 * X`). To build an array, place it next to the
  data: `xp.eye(p, dtype=X.dtype, device=device(X))`. Forgetting `device=` silently puts it
  on the CPU and the next operation fails on a GPU.

## 2. Where data is placed: the edges

Only these places may choose a device or move data between libraries:

| Where | What it does |
|---|---|
| `hdrlib.core.devices` | `Device` (library + device), `to_device(x, dev)`, `to_numpy(x)`, `device_of(x)`, seeded RNG (`standard_normal`, `uniform`), memory (`free_memory_bytes`, `empty_cache`, `oom_errors`) |
| `hdrlib.core.tiling` | `TiledImageProcessor`, `OnlineTiledImageProcessor`: move each tile to the device, unfold, call your function, stitch |
| experiment scripts | parse `--backend` into a `Device`, place the inputs once with `to_device`, call `hdrlib`, `to_numpy` the results before saving |

Everywhere else, inputs come in on a device and results go out on the same device.
If a test fails because two arrays live in different places, fix the caller; do not add a
conversion.

A function that **creates data from nothing** (a sampler, a manifold's `rand`) has no input
to take the device from: it takes a `device` argument, exactly like `xp.ones(..., device=)`,
and draws with the generators of `hdrlib.core.devices` so that a seed gives the same numbers
on every run.

The same goes for small **control data that lives on the host by design**: labels or
indices drawn by a NumPy generator that steer Python control flow (k-means initialisation,
cluster membership). They are placed next to the data with `to_device(index, device_of(X))`,
in a helper whose docstring says why. Data being computed on never makes that trip.

```python
from hdrlib.core.devices import Device, to_device, to_numpy
from hdrlib.core.tiling import TiledImageProcessor

dev = Device.from_str(args.backend)              # "torch-cuda", "numpy", ...
detector = GaussianGLRT()                         # no device: it computes where its input is
gpu_map = TiledImageProcessor(image, window_size=7, stride=1, fn=detector.compute,
                              device=dev, splitting="auto").run()
np.save("map.npy", to_numpy(gpu_map))
```

## 3. Use the standard spelling when there is one

| Don't | Do |
|---|---|
| `xp.swapaxes(X, -1, -2)`, `X.swapaxes(-1, -2)`, `X.T` on a stack | `X.mT` |
| `X.conj()` | `xp.conj(X)` |
| `X.conj().mT` (Hermitian transpose) | `xp.conj(X.mT)` or `herm(X)` from `hdrlib.core.xp` |
| `X.astype(dt)`, `X.to(dt)` | `xp.astype(X, dt)` |
| `xp.linalg.norm(v, axis=-1)` | `xp.linalg.vector_norm(v, axis=-1)` |
| `xp.linalg.norm(M, "fro", axis=(-2, -1))` | `xp.linalg.matrix_norm(M)` |
| `xp.concatenate`, `torch.cat` | `xp.concat` |
| `xp.transpose(X, dims)`, `X.permute(dims)` | `xp.permute_dims(X, dims)` |
| `xp.power`, `torch.pow` | `xp.pow` |
| `xp.array(v)`, `torch.tensor(v)` | `xp.asarray(v, dtype=..., device=...)` |
| `x[mask] = v` | `xpx.at(x)[mask].set(v)` (works on JAX's immutable arrays too) |
| `float(x)`, `x.item()` on a 0-d array | `to_scalar(x)` (one host sync, explicit) |
| `dim=`, `keepdim=` | `axis=`, `keepdims=` |
| dtype objects from another library (`np.complex128` with torch data) | `xp.complex128`, or `X.dtype` |

## 4. Where the standard has a gap: `hdrlib.core.xp`

A few operations `hdrlib` relies on are not in the standard. Each has one implementation
in `hdrlib.core.xp`, with a native fast path on libraries that have it and a fallback
written in standard operations, so it also runs on `array-api-strict`:

| Function | Notes |
|---|---|
| `einsum(subscripts, *operands)` | native on numpy/torch/cupy/jax; standard fallback for everything else |
| `herm(X)` | Hermitian transpose `conj(X.mT)` |
| `diag_embed(v)` | `(..., n) → (..., n, n)` |
| `batched_inv`, `batched_eigh` | the MPS complex `inv` workaround and CUDA batch chunking live here |
| `unfold2d(x, k, stride)` | sliding windows for images |

Use these rather than reaching for a library function directly. If you need a new one,
add it to `hdrlib.core.xp` with both paths and a test that compares them.

`einsum` is welcome: covariance algebra on batches reads better as `"...ij,...jk->...ik"`
than as a chain of reshapes. Prefer `@` when it is a plain matrix product.

## 5. Precision

* Never assume float64. MPS and Metal do not have it; take the dtype from the input.
* A computation that is wrong in single precision says so with
  `require_double(X, what=..., reason=...)`; do not silently upcast.
* Reduced-precision matrix products are off: a JAX device set up through
  `hdrlib.core.devices` forces `jax_default_matmul_precision="highest"`, since JAX on
  NVIDIA GPUs otherwise uses TF32 and the fixed-point estimators amplify it (6% error on
  the natural-gradient estimator). torch keeps TF32 off for matmul by default; leave it so.
* Dtype capabilities come from the library:
  `xp.__array_namespace_info__().default_dtypes(device=device(X))`.

## 6. Tests

* Parametrize over the `xp_backend` fixture: it yields each available backend, including
  `array-api-strict` on every machine (CI included).
* Build inputs with NumPy, place them with `to_device`, compare with `to_numpy`.
* The reference harness (`tests/reference/`) freezes outputs of every public entry point.
  A change that moves a reference is a numerical change: say so in the commit message.
