# Backend-agnostic code

Every estimator and detector in `hdrlib` is written once and runs on NumPy, PyTorch, CuPy
or JAX, on CPU, CUDA or Apple silicon, without a line of the algorithm changing. This page
explains how that is arranged, what it rests on, and what it costs. The day-to-day rules
for writing such code are on [Writing array-API code](array-api.md).

## The problem

The same covariance estimator should run on a laptop with nothing but NumPy, on a
workstation with an NVIDIA card, and on an Apple Silicon machine, and it should be the
*same* estimator in each case, or the results are not comparable.

Hard-coding NumPy gives up the GPU. Writing the estimator once per library gives four
implementations that drift apart, and benchmarks that compare implementations rather than
hardware. What is needed is one implementation whose compute library is decided by the
data it is given.

## The arrangement

`hdrlib` follows the [Python Array API standard](https://data-apis.org/array-api/latest/),
a common specification that NumPy, PyTorch, CuPy and JAX implement (directly or through
[`array-api-compat`](https://data-apis.org/array-api-compat/)). The rule that follows from
it: **an algorithm never imports a compute library, and never chooses a device.** It asks
its input which library it belongs to, and computes with that.

<figure class="infra-figure">
<div class="infra-scroll">
<svg viewBox="0 0 880 560" width="880" role="img"
     aria-label="Data flow: a backend command-line flag is parsed into a Device at the edge of the program; the inputs are placed on it once; the algorithm, written once, takes its array namespace from the data it receives; results come back to the host with to_numpy at the edge. Only devices, tiling and the experiment scripts choose where data lives.">
  <defs>
    <marker id="be-arrow" viewBox="0 0 10 10" refX="9" refY="5"
            markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--faint)"/>
    </marker>
  </defs>

  <g font-family="var(--font-ui)" font-size="13">

    <!-- the edge (top) -->
    <rect x="20" y="8" width="840" height="150" rx="10" fill="none" stroke="var(--line2)" stroke-dasharray="4 4"/>
    <text x="36" y="28" fill="var(--faint)" font-size="11">THE EDGE · experiment scripts, hdrlib.core.devices, hdrlib.core.tiling</text>

    <rect x="60" y="44" width="230" height="48" rx="8" fill="var(--card)" stroke="var(--line2)"/>
    <text x="175" y="66" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="12.5">--backend torch-cuda</text>
    <text x="175" y="83" text-anchor="middle" fill="var(--muted)" font-size="11.5">a runtime value</text>

    <path d="M 290 68 L 340 68" stroke="var(--line2)" fill="none" marker-end="url(#be-arrow)"/>

    <rect x="340" y="44" width="200" height="48" rx="8" fill="var(--accent-bg)" stroke="var(--accent-line)"/>
    <text x="440" y="66" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="12.5">Device(lib, device)</text>
    <text x="440" y="83" text-anchor="middle" fill="var(--body)" font-size="11.5">Device.from_str</text>

    <path d="M 540 68 L 590 68" stroke="var(--line2)" fill="none" marker-end="url(#be-arrow)"/>

    <rect x="590" y="44" width="230" height="48" rx="8" fill="var(--card)" stroke="var(--line2)"/>
    <text x="705" y="66" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="12.5">to_device(X, dev)</text>
    <text x="705" y="83" text-anchor="middle" fill="var(--muted)" font-size="11.5">inputs placed once</text>

    <text x="440" y="128" text-anchor="middle" fill="var(--muted)" font-size="11.5">images too large for the device go through TiledImageProcessor instead:</text>
    <text x="440" y="145" text-anchor="middle" fill="var(--muted)" font-family="var(--font-mono)" font-size="11">tile → to_device → unfold2d → fn(windows) → stitch</text>

    <path d="M 705 92 L 705 200 L 440 200 L 440 222" stroke="var(--line2)" fill="none" marker-end="url(#be-arrow)"/>

    <!-- the algorithm -->
    <rect x="130" y="222" width="620" height="128" rx="8" fill="var(--accent-bg)" stroke="var(--accent-line)"/>
    <text x="440" y="248" text-anchor="middle" fill="var(--ink)" font-size="13.5">the algorithm, written once</text>
    <text x="440" y="270" text-anchor="middle" fill="var(--ink)" font-family="var(--font-mono)" font-size="12">xp = array_namespace(X)</text>
    <text x="440" y="290" text-anchor="middle" fill="var(--body)" font-size="11.5">computes with xp, on the device X lives on; refuses mixed libraries or devices</text>
    <line x1="180" y1="304" x2="700" y2="304" stroke="var(--accent-line)"/>
    <text x="440" y="323" text-anchor="middle" fill="var(--muted)" font-size="11.5">where the standard has a gap, hdrlib.core.xp fills it once:</text>
    <text x="440" y="340" text-anchor="middle" fill="var(--muted)" font-family="var(--font-mono)" font-size="11">einsum · batched_eigh · batched_inv · unfold2d · require_double</text>

    <path d="M 440 350 L 440 392" stroke="var(--line2)" fill="none" marker-end="url(#be-arrow)"/>
    <text x="452" y="376" fill="var(--muted)" font-family="var(--font-mono)" font-size="11">result on the same device</text>

    <!-- back to the edge -->
    <rect x="255" y="392" width="370" height="52" rx="8" fill="var(--card-2)" stroke="var(--line2)"/>
    <text x="440" y="414" text-anchor="middle" fill="var(--ink)" font-size="12.5">to_numpy, at the edge only</text>
    <text x="440" y="432" text-anchor="middle" fill="var(--muted)" font-size="11.5">plots · .npz exports · assertions</text>

    <!-- aside -->
    <rect x="130" y="476" width="620" height="66" rx="8" fill="none" stroke="var(--line2)" stroke-dasharray="4 4"/>
    <text x="440" y="499" text-anchor="middle" fill="var(--muted)" font-size="11.5">Every test also runs on array-api-strict, an implementation that rejects anything</text>
    <text x="440" y="516" text-anchor="middle" fill="var(--muted)" font-size="11.5">outside the standard: library-specific code cannot creep back in unnoticed.</text>
    <text x="440" y="532" text-anchor="middle" fill="var(--faint)" font-size="11">uv run python -m tests.reference.harness check --backend array-api-strict</text>

  </g>
</svg>
</div>
<figcaption>The device is chosen once, at the edge; everything inside is written a single time and follows the data.</figcaption>
</figure>

## The patterns

### The namespace comes from the data

```python
from hdrlib.core.xp import array_namespace

def scm(X):
    xp = array_namespace(X)
    return X.mT @ xp.conj(X) / X.shape[-2]
```

That is the complete NumPy, torch, CuPy and JAX implementation. There is no `backend`
argument: an estimator object is not tied to a device, and the same `TylerEstimator()` can
be called on a NumPy array and then on a CUDA tensor. Passing arrays from two libraries, or
from two devices, raises a `TypeError` instead of converting behind the caller's back.

### A device is a value, at the edge

Something still has to decide where data goes: the experiment script, from its `--backend`
flag. `Device` holds two independent things, which library and which device, and
validates the pair once:

```python
from hdrlib.core.devices import Device, to_device, to_numpy

dev = Device.from_str("torch-cuda")      # Device(lib="torch", device="cuda")
X = to_device(X_numpy, dev)              # placed once
C = TylerEstimator().compute(X)          # runs on the GPU because X is there
np.savez("out.npz", C=to_numpy(C))       # back to the host, at the edge
```

The string round-trips (`str(dev) == "torch-cuda"`), which is what lets a device travel
from a flag, through a qanat run record, into a results sidecar and back.

Functions that create data from nothing (samplers, a manifold's `rand`) have no input to
take a device from; they take `device=`, like `xp.ones`, and draw from seeded streams that
give the same numbers on every run.

### The gaps of the standard are filled once

The standard is deliberately small. Where `hdrlib` needs more, `hdrlib.core.xp` provides
one implementation with a native fast path and a fallback written in standard operations:

* **`einsum`**, which the covariance algebra uses everywhere, is native on NumPy, torch,
  CuPy and JAX, after promoting the operands to a common dtype (the libraries disagree on
  mixed real/complex inputs). Elsewhere a fallback built from broadcasting, products and
  sums takes over.
* **`batched_eigh`** maps `jax.vmap` over batch dimensions on JAX and chunks stacks larger
  than 16 000 matrices on CUDA, to stay inside cuSOLVER's limits.
* **`batched_inv`** computes `solve(X, I)` on MPS, where torch still has no complex `inv`;
  the SAR estimators, which invert a covariance at every iteration, never find out.
* **`unfold2d`** extracts sliding windows from an image time series: `torch.nn.Unfold` on
  torch, strided views on NumPy and CuPy, strided slices elsewhere.

## GPU memory: the layer nobody else provides

The standard says how to compute; it says nothing about running out of memory. A detector
working on sliding windows needs, for an `H x W` image, `(H-k+1)(W-k+1)` windows of
`k² x C` pixels per date: one or two orders of magnitude more memory than the image. A SAR
scene does not fit on any GPU that way.

`hdrlib.core.tiling` handles it explicitly:

```python
from hdrlib.core.tiling import TiledImageProcessor

detector = GaussianGLRT()
proc = TiledImageProcessor(image, window_size=7, stride=1, fn=detector.compute,
                           device=dev, splitting="auto", output="host")
detection_map = proc.run()
```

* **Tiles are sized from the device's free memory**, queried per library
  (`free_memory_bytes`: CUDA and CuPy driver info, Metal's recommended working set on MPS,
  the JAX allocator's limit), and optionally from the detector's own cost per window
  (`bytes_per_window`), since the per-window covariances, not the windows, are usually the
  largest allocation.
* **Tiles are cut in the grid of window positions**, so every window of the image is a
  window of exactly one tile, and the stitched map equals the map of the whole image at
  any stride. Tests check this for every grid.
* **Peak memory is one tile.** Each tile's temporaries are released, and the allocator's
  cache emptied, before the next tile is placed.
* **Out-of-memory is recovered.** An OOM on a tile refines the grid (twice as many tiles)
  and starts over, up to `max_retries` times. Tiles are deterministic, so the result is the
  same as if the right grid had been chosen first.
* **`output="host"`** stitches on the CPU, for maps too large to keep on the GPU.

`OnlineTiledImageProcessor` does the same for online detectors, which keep a state per
pixel across dates: each tile's detector is initialised on the first two dates and updated
date by date, on the device, before the next tile.

The tiling processors are an edge, like the scripts: they choose where each tile goes. The
detector they call does not; it receives windows already on the device and must return its
map on that same device. A detector that returns, say, a NumPy map for torch windows is
refused with a `TypeError`, not silently converted.

## Why bother

**One implementation is one thing to trust.** The test suite runs every public function on
every available backend, and a reference harness (`tests/reference/`) freezes their outputs
per backend: a change that moves a number is a test failure, not a figure nobody notices
has changed. A backend-specific bug surfaces as a disagreement.

**Benchmarks compare hardware, not implementations.** A GPU timing set against a CPU timing
times identical code.

**The parallelisation strategy becomes a choice.** The Monte-Carlo harness fans NumPy trials
out over a `multiprocessing.Pool`, and stacks trials into a batch dimension on array
backends. Same experiment, same estimator, selected by a string on the command line.

**A laptop stays a first-class target.** CuPy and JAX are optional extras, imported only
when requested. The base install has no GPU dependency and every experiment runs.

**It is not a private convention.** The code follows a published standard that the
libraries themselves implement and test against, so a student picking up `hdrlib` learns
something that transfers, and a library that adopts the standard later (or a new one)
works without changes to `hdrlib`.

## What it costs

The standard is smaller than any one library. Some things have to be spelled its way
(`X.mT`, `xp.permute_dims`, `xpx.at(x)[mask].set(v)` instead of in-place assignment), and
`array-api-strict` in the tests enforces it.

The hardware still leaks through. MPS has no 64-bit floats, so SAR data runs there in
complex64; computations that are wrong in single precision (random-matrix corrections,
k-means on Fisher distances) refuse it with `require_double` rather than return a wrong
answer. JAX on Metal rejects complex dtypes outright. JAX disables 64-bit by default. None
of this is hidden; each is documented where it is handled.

And the discipline has to be kept: a single `np.` inside an estimator works on NumPy and
fails elsewhere. Running the tests on `array-api-strict` is what keeps that visible.

The API is documented under [`hdrlib.core.xp`](api/core/xp.md),
[`hdrlib.core.devices`](api/core/devices.md) and [`hdrlib.core.tiling`](api/core/tiling.md).
