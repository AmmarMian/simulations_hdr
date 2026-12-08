<div class="page-header">
  <div class="eyebrow">Reference</div>
  <h1>API</h1>
  <p class="standfirst">Four subpackages — <code>hdrlib.core</code> (generic infrastructure),
  <code>hdrlib.learning</code> (covariance-based segmentation), <code>hdrlib.sar</code>
  (SAR change detection), and <code>hdrlib.sonar</code> (sonar target detection).
  All public classes and functions are documented with type signatures and
  NumPy-style docstrings.</p>
</div>

<div class="api-section">
  <div class="api-section-head">
    <span class="api-section-num">hdrlib.core</span>
    <span class="api-section-title">Generic infrastructure shared across modalities</span>
  </div>
  <div class="api-index">

  <a class="api-card" href="core/xp/">
    <div class="api-card-head">
      <span class="api-mod">core.xp</span>
      <span class="api-badge">utility</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">The array namespace: <code>array_namespace</code> from the data (Array API standard), plus what the standard lacks — <code>einsum</code> with a standard fallback, <code>batched_eigh</code>, <code>batched_inv</code>, <code>unfold2d</code>.</p>
    </div>
  </a>

  <a class="api-card" href="core/devices/">
    <div class="api-card-head">
      <span class="api-mod">core.devices</span>
      <span class="api-badge">utility</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Where data lives: <code>Device</code> from a <code>--backend</code> string, <code>to_device</code>, <code>to_numpy</code>, seeded RNG streams, free and peak memory per device.</p>
    </div>
  </a>

  <a class="api-card" href="core/tiling/">
    <div class="api-card-head">
      <span class="api-mod">core.tiling</span>
      <span class="api-badge">utility</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">GPU memory management for images: <code>TiledImageProcessor</code> and <code>OnlineTiledImageProcessor</code> size tiles to the free memory, retry on out-of-memory with a finer grid, and stitch the maps.</p>
    </div>
  </a>

  <a class="api-card" href="core/estimation/">
    <div class="api-card-head">
      <span class="api-mod">core.estimation</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Fixed-point M-estimators: Tyler, Huber, Student-t, SCM, and
      natural-gradient scaled-Gaussian. Run wherever their input lives; batched.</p>
    </div>
  </a>

  <a class="api-card" href="core/detection/">
    <div class="api-card-head">
      <span class="api-mod">core.detection</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Abstract base classes <code>Detector</code> and
      <code>OnlineDetector</code>. Subclass to implement new GLRT-based decision statistics.</p>
    </div>
  </a>

  <a class="api-card" href="core/manifolds/">
    <div class="api-card-head">
      <span class="api-mod">core.manifolds</span>
      <span class="api-badge">geometry</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Riemannian manifold primitives: matrix square roots, logarithms,
      geodesic distances, and tangent-space projections for HPD, SHPD, and product manifolds.</p>
    </div>
  </a>

  <a class="api-card" href="core/simulation/">
    <div class="api-card-head">
      <span class="api-mod">core.simulation</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Generic data generators: Gaussian and DCG distributions under
      H₀ and H₁, log-spaced T-vectors, and true covariance constructors.</p>
    </div>
  </a>

  <a class="api-card" href="core/mc/">
    <div class="api-card-head">
      <span class="api-mod">core.mc</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">MC infrastructure shared across all experiment scripts:
      <code>MCResultExporter</code>, CLI argument helpers, chunked trial ranges,
      and backend warm-up utilities.</p>
    </div>
  </a>

  <a class="api-card" href="core/exporter/">
    <div class="api-card-head">
      <span class="api-mod">core.exporter</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Structured result export with git provenance. Saves NumPy
      arrays alongside run metadata — parameters, timestamp, and commit SHA.</p>
    </div>
  </a>

  <a class="api-card" href="core/plot_style/">
    <div class="api-card-head">
      <span class="api-mod">core.plot_style</span>
      <span class="api-badge">style</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Dark serif matplotlib theme. Call <code>apply_style()</code>
      once per process to configure rcParams globally.</p>
    </div>
  </a>

  <a class="api-card" href="core/plotly_style/">
    <div class="api-card-head">
      <span class="api-mod">core.plotly_style</span>
      <span class="api-badge">style</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Plotly design tokens for the docs design system.
      Colour constants, font stacks, and <code>hex_to_rgba()</code>.</p>
    </div>
  </a>

  </div>
</div>

<div class="api-section">
  <div class="api-section-head">
    <span class="api-section-num">hdrlib.learning</span>
    <span class="api-section-title">Covariance-based segmentation on the SPD cone</span>
  </div>
  <div class="api-index">

  <a class="api-card" href="learning/rmt/">
    <div class="api-card-head">
      <span class="api-mod">learning.rmt</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Random-matrix corrections to the affine-invariant geometry:
      the corrected Fisher distance and Fréchet mean, plus the shrinkage estimators
      they are compared against.</p>
    </div>
  </a>

  <a class="api-card" href="learning/clustering/">
    <div class="api-card-head">
      <span class="api-mod">learning.clustering</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">K-means on the cone, with and without the correction, sharing
      one alternation loop. Label matching and segmentation scores.</p>
    </div>
  </a>

  <a class="api-card" href="learning/hyperspectral/">
    <div class="api-card-head">
      <span class="api-mod">learning.hyperspectral</span>
      <span class="api-badge">data</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Download and read the AVIRIS/ROSIS scenes, then the
      mean-removal &rarr; PCA &rarr; sliding-window &rarr; covariance pipeline.</p>
    </div>
  </a>

  </div>
</div>

<div class="api-section">
  <div class="api-section-head">
    <span class="api-section-num">hdrlib.sar</span>
    <span class="api-section-title">SAR change detection under elliptical distributions</span>
  </div>
  <div class="api-index">

  <a class="api-card" href="sar/detectors/">
    <div class="api-card-head">
      <span class="api-mod">sar.detectors</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Offline and online GLRT detectors: Gaussian, DCG, and
      Kronecker-structured models. Implements <code>GaussianGLRT</code>,
      <code>DeterministicCompoundGaussianGLRT</code>, <code>ScaleAndShapeKroneckerGLRT</code>,
      and their online counterparts.</p>
    </div>
  </a>

  <a class="api-card" href="sar/estimation_kronecker/">
    <div class="api-card-head">
      <span class="api-mod">sar.estimation_kronecker</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">MM algorithms for Kronecker-structured scatter estimation under
      H₀ and H₁. Riemannian gradient descent with Armijo line-search.</p>
    </div>
  </a>

  <a class="api-card" href="sar/estimation_online/">
    <div class="api-card-head">
      <span class="api-mod">sar.estimation_online</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Online (sample-by-sample) estimators for streaming SAR data.
      Natural-gradient updates on the HPD manifold and an online Kronecker estimator.</p>
    </div>
  </a>

  <a class="api-card" href="sar/detection_online/">
    <div class="api-card-head">
      <span class="api-mod">sar.detection_online</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Online detector implementations: <code>OnlineGaussianGLRT</code>,
      <code>OnlineDCGDetector</code>, and <code>OnlineKroneckerDetector</code>
      with recursive state updates.</p>
    </div>
  </a>

  <a class="api-card" href="sar/simulation/">
    <div class="api-card-head">
      <span class="api-mod">sar.simulation</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">SAR-specific data generators: H₁ change-point data for Gaussian,
      DCG, and Kronecker models; Kronecker ground-truth covariance construction.</p>
    </div>
  </a>

  <a class="api-card" href="sar/mc/">
    <div class="api-card-head">
      <span class="api-mod">sar.mc</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">SAR MC aggregation: online/offline convergence statistics,
      H₁ power curves, plot templates, and the <code>finish_h0</code> / <code>finish_h1</code>
      export helpers.</p>
    </div>
  </a>

  <a class="api-card" href="sar/plotting/">
    <div class="api-card-head">
      <span class="api-mod">sar.plotting</span>
      <span class="api-badge">utility</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">SAR plotting utilities.</p>
    </div>
  </a>

  </div>
</div>

<div class="api-section">
  <div class="api-section-head">
    <span class="api-section-num">hdrlib.sonar</span>
    <span class="api-section-title">Sonar target detection under MSG noise</span>
  </div>
  <div class="api-index">

  <a class="api-card" href="sonar/detectors/">
    <div class="api-card-head">
      <span class="api-mod">sonar.detectors</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Known-M and adaptive detectors for the two-array sonar model:
      M-NMF-G/R/I, NMF single-array, MIMO matched filter, and adaptive variants
      using SCM or 2TYL covariance estimates.</p>
    </div>
  </a>

  <a class="api-card" href="sonar/estimation/">
    <div class="api-card-head">
      <span class="api-mod">sonar.estimation</span>
      <span class="api-badge">core</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Two-array Tyler MLE (2TYL): fixed-point estimator for MSG
      covariance with per-array texture parameters τ₁, τ₂. Trace-normalised and
      convergence-checked at each iteration.</p>
    </div>
  </a>

  <a class="api-card" href="sonar/simulation/">
    <div class="api-card-head">
      <span class="api-mod">sonar.simulation</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Two-array sonar data model: Toeplitz cross-covariance,
      far-field steering matrix, H₀/H₁ primary data generation, secondary data,
      and SNR sweep helpers.</p>
    </div>
  </a>

  <a class="api-card" href="sonar/mc/">
    <div class="api-card-head">
      <span class="api-mod">sonar.mc</span>
      <span class="api-badge">experiment</span>
    </div>
    <div class="api-card-body">
      <p class="api-desc">Sonar MC aggregation: PD-vs-SNR curves, PFA-vs-threshold,
      PD angle maps, and 2TYL convergence diagnostics. Standalone plot-script
      templates for all four experiment types.</p>
    </div>
  </a>

  </div>
</div>
