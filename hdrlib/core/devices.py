"""Where arrays live: devices, placement, random numbers and memory.

This is one of the *edges* of hdrlib (see ``docs/docs/array-api.md``): the
computational code never chooses a device, it computes where its inputs are.
Choosing, moving and creating is done here, by experiment scripts and by the
tiling managers.

A :class:`Device` names a compute library and a device on it::

    dev = Device.from_str("torch-cuda")      # what --backend parses to
    X = to_device(X_numpy, dev)              # place the data once
    S = SCMEstimator().compute(X)            # computes on the GPU
    S_np = to_numpy(S)                       # back to the host to save

``to_device`` carries the precision policy of the hardware: 64-bit types are
narrowed on torch-mps (no float64 there) and jax-metal, and complex data is
refused on jax-metal (no complex types at all).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np

# XLA's GPU reductions are not deterministic by default: the same case gave
# different float32 roundings from run to run, enough to change an iteration
# count. Deterministic ops make JAX GPU results reproducible. XLA reads the
# flag once, when its GPU backend initialises, so it is set at import, before
# anything (a test's availability probe included) can initialise JAX.
if "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()

_VALID = {
    "numpy": {"cpu"},
    "torch": {"cpu", "cuda", "mps"},
    "cupy": {"cuda"},
    "jax": {"cpu", "cuda", "metal"},
    # The reference implementation of the standard, with nothing else: used by
    # the tests to catch non-standard code. Not for computing.
    "array_api_strict": {"cpu"},
}
_ALIASES = {
    "numpy": ("numpy", "cpu"),
    "torch-cpu": ("torch", "cpu"),
    "torch-cuda": ("torch", "cuda"),
    "torch-mps": ("torch", "mps"),
    "cupy": ("cupy", "cuda"),
    "cupy-cuda": ("cupy", "cuda"),
    "jax-cpu": ("jax", "cpu"),
    "jax-cuda": ("jax", "cuda"),
    "jax-metal": ("jax", "metal"),
    "array-api-strict": ("array_api_strict", "cpu"),
}
CHOICES = sorted(_ALIASES)


@dataclass(frozen=True)
class Device:
    """A compute library and a device on it (``"torch-cuda"``, ``"numpy"``…)."""

    lib: Literal["numpy", "torch", "cupy", "jax", "array_api_strict"]
    device: str = "cpu"

    def __post_init__(self):
        if self.lib not in _VALID:
            raise ValueError(f"Unknown lib {self.lib!r}. Valid choices: {sorted(_VALID)}")
        if self.device not in _VALID[self.lib]:
            raise ValueError(
                f"Device {self.device!r} is not valid for lib={self.lib!r}. "
                f"Valid choices: {sorted(_VALID[self.lib])}"
            )
        if self.lib == "jax":
            _pin_jax_default_device(self.device)

    @classmethod
    def from_str(cls, s: Union[str, "Device"]) -> "Device":
        if isinstance(s, Device):
            return s
        if s not in _ALIASES:
            raise ValueError(f"Unknown device string {s!r}. Valid choices: {CHOICES}")
        return cls(*_ALIASES[s])

    def __str__(self) -> str:
        # The spelling of the --backend choices, so from_str(str(d)) == d.
        if self.lib in ("numpy", "cupy"):
            return self.lib
        if self.lib == "array_api_strict":
            return "array-api-strict"
        return f"{self.lib}-{self.device}"

    @property
    def is_gpu(self) -> bool:
        return self.device in {"cuda", "mps", "metal"}

    @property
    def xp(self):
        """The standard namespace to create arrays with on this device."""
        return namespace(self)

    @property
    def native(self):
        """The library's own device object, for ``xp.asarray(..., device=dev.native)``."""
        if self.lib == "torch":
            import torch

            return torch.device(self.device)
        if self.lib == "jax":
            import jax

            return jax.devices("gpu" if self.device == "cuda" else self.device)[0]
        if self.lib == "cupy":
            import cupy

            return cupy.cuda.Device()
        if self.lib == "array_api_strict":
            import array_api_strict

            return array_api_strict.Device()
        return "cpu"


def _pin_jax_default_device(device: str) -> None:
    # Pin JAX's default device so that every jnp constructor lands on it. On
    # Apple silicon JAX defaults to Metal, where any complex dtype crashes.
    try:
        import jax
    except ImportError:
        return
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    platform = "gpu" if device == "cuda" else device
    # On NVIDIA GPUs JAX runs float32 matrix products in TF32 by default (a
    # 10-bit mantissa). The fixed-point estimators amplify that error: Tyler
    # moved by ~1e-3 relative and the natural-gradient estimator by ~6e-2
    # against float64, where full float32 gives ~1e-6. torch (TF32 off for
    # matmul by default) and CuPy are not affected.
    jax.config.update("jax_default_matmul_precision", "highest")
    try:
        jax.config.update("jax_default_device", jax.devices(platform)[0])
    except RuntimeError as e:
        available = [d.platform for d in jax.devices()]
        raise RuntimeError(
            f"JAX cannot use device {device!r}. Available JAX devices: {available}."
        ) from e


DeviceLike = Union[str, Device]


def namespace(dev: DeviceLike):
    """The ``array_api_compat`` namespace of a device's library."""
    lib = Device.from_str(dev).lib
    try:
        if lib == "numpy":
            import array_api_compat.numpy as m
        elif lib == "torch":
            import array_api_compat.torch as m
        elif lib == "cupy":
            import array_api_compat.cupy as m
        elif lib == "array_api_strict":
            import array_api_strict as m
        else:
            import jax.numpy as m  # JAX implements the standard natively
    except ImportError:
        extra = {"cupy": "cupy", "jax": "jax  (or jax-cuda / jax-metal)",
             "array_api_strict": "the dev group"}.get(lib, lib)
        raise ImportError(f"Device {dev!s} needs {lib}: uv sync --extra {extra}") from None
    return m


def device_of(x) -> Device:
    """The :class:`Device` an array lives on."""
    mod = type(x).__module__.split(".")[0]
    if mod == "numpy":
        return Device("numpy")
    if mod == "torch":
        return Device("torch", x.device.type)
    if mod == "cupy":
        return Device("cupy", "cuda")
    if mod == "array_api_strict":
        return Device("array_api_strict")
    if mod in ("jax", "jaxlib"):
        (d,) = x.devices()
        return Device("jax", "cuda" if d.platform == "gpu" else d.platform)
    raise TypeError(f"no hdrlib Device for arrays of type {type(x).__qualname__}")


# ── Placement ─────────────────────────────────────────────────────────────────

_MPS_NARROW = {"float64": "float32", "complex128": "complex64"}


def to_numpy(x) -> np.ndarray:
    """Copy (or view) any array on the host as a NumPy array."""
    if isinstance(x, np.ndarray):
        return x
    mod = type(x).__module__.split(".")[0]
    if mod == "torch":
        return x.detach().cpu().numpy()
    if mod == "cupy":
        import cupy

        return cupy.asnumpy(x)
    return np.asarray(x)


def to_device(x, dev: DeviceLike):
    """Place *x* on *dev*, converting library and narrowing precision if needed.

    * torch-mps: float64 → float32, complex128 → complex64.
    * jax-metal: float64 → float32; complex raises ``TypeError``.
    * Arrays already on *dev* are returned as they are (no copy).
    """
    dev = Device.from_str(dev)
    if dev.lib == "numpy":
        return to_numpy(x)

    if dev.lib == "torch":
        import torch

        t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
        if dev.device == "mps":
            name = str(t.dtype).removeprefix("torch.")
            if name in _MPS_NARROW:
                t = t.to(getattr(torch, _MPS_NARROW[name]))
        return t.to(device=dev.device)

    if dev.lib == "array_api_strict":
        import array_api_strict

        if type(x).__module__.startswith("array_api_strict"):
            return x
        return array_api_strict.asarray(np.array(to_numpy(x), copy=True))

    if dev.lib == "cupy":
        try:
            import cupy
        except ImportError:
            raise ImportError("Device cupy needs CuPy: uv sync --extra cupy") from None
        if type(x).__module__.startswith("cupy"):
            return x
        return cupy.asarray(to_numpy(x))

    import jax

    if type(x).__module__.split(".")[0] in ("jax", "jaxlib"):
        return jax.device_put(x, dev.native)
    # Through NumPy, never jnp.asarray: on Apple silicon that stages through
    # Metal even when targeting the CPU, which fails for complex dtypes.
    a = to_numpy(x)
    if dev.device == "metal":
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        elif np.iscomplexobj(a):
            raise TypeError(
                f"JAX Metal has no complex dtypes (got {a.dtype}). Use torch-mps "
                "(complex64 on the Apple GPU) or jax-cpu."
            )
    return jax.device_put(a, dev.native)


# ── Random numbers ────────────────────────────────────────────────────────────
# Each library's own generator, so data can be drawn on the device without a
# host round trip. The streams are those of the former backend.sample_* and
# must stay so: the reference outputs (core.devices.*) freeze them.


def standard_normal(shape, dev: DeviceLike, seed: Optional[int] = None):
    """Standard normal samples of *shape* on *dev*.

    For JAX, ``seed=None`` means ``seed=0`` (JAX has no global state).
    """
    dev = Device.from_str(dev)
    shape = tuple(shape)
    if dev.lib == "array_api_strict":
        return to_device(np.random.default_rng(seed).standard_normal(shape), dev)
    if dev.lib == "torch":
        import torch

        if seed is None:
            return torch.randn(*shape, device=dev.native)
        g = torch.Generator(device=dev.native)
        g.manual_seed(seed)
        return torch.randn(*shape, generator=g, device=dev.native)
    if dev.lib == "cupy":
        import cupy

        return cupy.random.default_rng(seed).standard_normal(shape)
    if dev.lib == "jax":
        import jax

        a = jax.random.normal(jax.random.PRNGKey(0 if seed is None else seed), shape=shape)
        return jax.device_put(a, dev.native)
    return np.random.default_rng(seed).standard_normal(shape)


def uniform(shape, dev: DeviceLike, seed: Optional[int] = None, low: float = 0.0, high: float = 1.0):
    """Uniform samples on ``[low, high)`` of *shape* on *dev*."""
    dev = Device.from_str(dev)
    shape = tuple(shape)
    if dev.lib == "array_api_strict":
        return to_device(np.random.default_rng(seed).uniform(low=low, high=high, size=shape), dev)
    if dev.lib == "torch":
        import torch

        if seed is None:
            u = torch.rand(*shape, device=dev.native)
        else:
            g = torch.Generator(device=dev.native)
            g.manual_seed(seed)
            u = torch.rand(*shape, generator=g, device=dev.native)
        return low + (high - low) * u
    if dev.lib == "cupy":
        import cupy

        return cupy.random.default_rng(seed).uniform(low=low, high=high, size=shape)
    if dev.lib == "jax":
        import jax

        key = jax.random.PRNGKey(0 if seed is None else seed)
        return jax.device_put(jax.random.uniform(key, shape=shape, minval=low, maxval=high), dev.native)
    return np.random.default_rng(seed).uniform(low=low, high=high, size=shape)


# ── Memory ────────────────────────────────────────────────────────────────────


def free_memory_bytes(dev: DeviceLike) -> Optional[int]:
    """Memory currently available for new arrays on *dev*, or ``None`` if unknown.

    * torch-cuda / cupy: the driver's free memory.
    * torch-mps: Metal's recommended working set minus what the allocator holds
      (unified memory: this is shared with the CPU).
    * jax-cuda: the allocator's limit minus what it has in use.
    * CPU: available physical memory where the OS reports it.
    """
    dev = Device.from_str(dev)
    if dev.lib == "torch" and dev.device == "cuda":
        import torch

        return int(torch.cuda.mem_get_info(device=dev.native)[0])
    if dev.lib == "torch" and dev.device == "mps":
        import torch

        return max(int(torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()), 0)
    if dev.lib == "cupy":
        import cupy

        return int(cupy.cuda.runtime.memGetInfo()[0])
    if dev.lib == "jax" and dev.is_gpu:
        stats = dev.native.memory_stats() or {}
        if "bytes_limit" in stats:
            return int(stats["bytes_limit"] - stats.get("bytes_in_use", 0))
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None  # macOS does not report available pages


def empty_cache(dev: DeviceLike) -> None:
    """Return cached, unused blocks of the device allocator to the system."""
    dev = Device.from_str(dev)
    if dev.lib == "torch" and dev.device == "cuda":
        import torch

        torch.cuda.empty_cache()
    elif dev.lib == "torch" and dev.device == "mps":
        import torch

        torch.mps.empty_cache()
    elif dev.lib == "cupy":
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()


def reset_peak_memory(dev: DeviceLike) -> None:
    dev = Device.from_str(dev)
    if dev.lib == "torch" and dev.device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()


def peak_memory_bytes(dev: DeviceLike) -> Optional[int]:
    """Peak allocated memory since the last reset, where the library tracks it."""
    dev = Device.from_str(dev)
    if dev.lib == "torch" and dev.device == "cuda":
        import torch

        return int(torch.cuda.max_memory_allocated())
    if dev.lib == "cupy":
        import cupy

        return int(cupy.get_default_memory_pool().used_bytes())
    if dev.lib == "jax" and dev.is_gpu:
        stats = dev.native.memory_stats() or {}
        return stats.get("peak_bytes_in_use")
    return None


def oom_errors(dev: DeviceLike) -> tuple[type[BaseException], ...]:
    """Exception types meaning "out of memory" on *dev*, for ``except`` clauses."""
    dev = Device.from_str(dev)
    errors: list[type[BaseException]] = [MemoryError]
    if dev.lib == "torch":
        import torch

        errors.append(torch.OutOfMemoryError)
    elif dev.lib == "cupy":
        from cupy.cuda.memory import OutOfMemoryError

        errors.append(OutOfMemoryError)
    elif dev.lib == "jax":
        try:
            from jax.errors import JaxRuntimeError

            errors.append(JaxRuntimeError)  # RESOURCE_EXHAUSTED surfaces as this
        except ImportError:
            pass
    return tuple(errors)


def is_oom(exc: BaseException, dev: DeviceLike) -> bool:
    """True if *exc* is an out-of-memory error on *dev*.

    JAX reports exhaustion as a generic runtime error, recognised by its text.
    """
    if not isinstance(exc, oom_errors(dev)):
        return False
    if Device.from_str(dev).lib == "jax" and not isinstance(exc, MemoryError):
        return "RESOURCE_EXHAUSTED" in str(exc) or "out of memory" in str(exc).lower()
    return True
