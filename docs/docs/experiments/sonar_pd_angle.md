<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/2-detection/">2 · Detection</a>
<span class="sep">/</span>
<span class="here">sonar_pd_angle</span>
</nav>

# sonar_pd_angle

MC PD vs (theta1, theta2) angle map for sonar two-array detectors at fixed SNR

**Tags:** `sonar`  `detection`  `monte-carlo`  `angle-map`

## Run

```sh
uv run python 2-detection/sonar_experiments/mc_simulations/mc_pd_angle.py
```

<span class="marginnote">
  <span class="mn-label">Run · pd-angle</span>
  <code>--n-trials 1000</code><br>
  <code>--seed 42</code><br>
  <code>--backend numpy</code><br>
  <code>--m 64</code><br>
  <code>--beta 0.0003</code><br>
  <code>--rho1 0.4</code><br>
  <code>--rho2 0.9</code><br>
  <code>--theta1 45.0</code><br>
  <code>--theta2 45.0</code><br>
  <code>--k-dist gaussian</code><br>
  <code>--nu 0.5</code><br>
  <code>--snr-min -25.0</code><br>
  <code>--snr-max 5.0</code><br>
  <code>--n-snr 150</code><br>
  <code>--pfa 0.01</code><br>
  <code>--theta-min 40.0</code><br>
  <code>--theta-max 50.0</code><br>
  <code>--n-theta 101</code><br>
  <code>--snr-db -5.0</code><br>
  <code>--n-trials-h0 20000</code><br>
  <code>--chunk-size 200</code><br>
  <code>--detectors SA-1,SA-2,M-NMF-G,M-NMF-R</code><br>
  <span class="mn-date">a5d445d + uncommitted changes · 2026-12-07</span>
</span>


<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/2-detection/sonar_experiments/mc_simulations/mc_pd_angle.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">344 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">2-detection/sonar_experiments/mc_simulations/mc_pd_angle.py</p>
<div class="highlight"><pre><span></span><span class="ch">#!/usr/bin/env python</span>
<span class="sd">&quot;&quot;&quot;MC PD vs (theta1, theta2) angle map for sonar two-array detectors.</span>

<span class="sd">Sweeps over a 2-D grid of steering angles at a fixed SNR (--snr-db) and</span>
<span class="sd">fixed nominal PFA.  Threshold is calibrated from H0 trials with the</span>
<span class="sd">nominal steering direction.  Produces one PD heatmap per detector.</span>

<span class="sd">The angle grid is symmetric and covers both arrays simultaneously.</span>

<span class="sd">Backend selection:</span>
<span class="sd">  numpy     → multiprocessing.Pool for H0 (trial chunks) and H1 (angle grid cells)</span>
<span class="sd">  all other → chunked batched path on device</span>
<span class="sd">&quot;&quot;&quot;</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">__future__</span><span class="w"> </span><span class="kn">import</span> <span class="n">annotations</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">logging</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">math</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">os</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">multiprocessing</span><span class="w"> </span><span class="kn">import</span> <span class="n">Pool</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">pathlib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Path</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">rich.progress</span><span class="w"> </span><span class="kn">import</span> <span class="n">BarColumn</span><span class="p">,</span> <span class="n">Progress</span> <span class="k">as</span> <span class="n">RichProgress</span><span class="p">,</span> <span class="n">TextColumn</span><span class="p">,</span> <span class="n">TimeElapsedColumn</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.devices</span><span class="w"> </span><span class="kn">import</span> <span class="n">Device</span><span class="p">,</span> <span class="n">to_device</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.estimation</span><span class="w"> </span><span class="kn">import</span> <span class="n">SCMEstimator</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.mc</span><span class="w"> </span><span class="kn">import</span> <span class="p">(</span>
    <span class="n">Progress</span><span class="p">,</span>
    <span class="n">MCResultExporter</span><span class="p">,</span>
    <span class="n">chunk_trial_ranges</span><span class="p">,</span>
    <span class="n">make_mc_parser</span><span class="p">,</span>
    <span class="n">maybe_empty_cache</span><span class="p">,</span>
    <span class="n">timed_run</span><span class="p">,</span>
<span class="p">)</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.sonar</span><span class="w"> </span><span class="kn">import</span> <span class="n">detectors</span> <span class="k">as</span> <span class="n">det</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.sonar</span><span class="w"> </span><span class="kn">import</span> <span class="n">estimation</span> <span class="k">as</span> <span class="n">est</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.sonar</span><span class="w"> </span><span class="kn">import</span> <span class="n">mc</span> <span class="k">as</span> <span class="n">smc</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.sonar</span><span class="w"> </span><span class="kn">import</span> <span class="n">simulation</span> <span class="k">as</span> <span class="n">sim</span>

<span class="n">logger</span> <span class="o">=</span> <span class="n">logging</span><span class="o">.</span><span class="n">getLogger</span><span class="p">(</span><span class="vm">__name__</span><span class="p">)</span>

<span class="n">_CHUNK</span> <span class="o">=</span> <span class="mi">200</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Detector registry</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="c1"># Known-covariance detectors only by default: the map measures the angular</span>
<span class="c1"># selectivity of each test, and the adaptive variants (a 2m x 2m Tyler fixed</span>
<span class="c1"># point per trial and per cell) would multiply the cost by ~100 for a question</span>
<span class="c1"># the figure does not ask.</span>
<span class="n">DEFAULT_DETECTORS</span> <span class="o">=</span> <span class="p">(</span><span class="s2">&quot;SA-1&quot;</span><span class="p">,</span> <span class="s2">&quot;SA-2&quot;</span><span class="p">,</span> <span class="s2">&quot;M-NMF-G&quot;</span><span class="p">,</span> <span class="s2">&quot;M-NMF-R&quot;</span><span class="p">)</span>

<span class="n">_FACTORIES</span> <span class="o">=</span> <span class="p">{</span>
    <span class="s2">&quot;SA-1&quot;</span><span class="p">:</span>    <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">NMFSingleArray</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">,</span> <span class="n">array_idx</span><span class="o">=</span><span class="mi">0</span><span class="p">),</span>
    <span class="s2">&quot;SA-2&quot;</span><span class="p">:</span>    <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">NMFSingleArray</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">,</span> <span class="n">array_idx</span><span class="o">=</span><span class="mi">1</span><span class="p">),</span>
    <span class="s2">&quot;M-NMF-G&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">MNMFGlrt</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span>
    <span class="s2">&quot;M-NMF-R&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">MNMFRao</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span>
    <span class="s2">&quot;M-NMF-I&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">MNMFIndependent</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span>
    <span class="s2">&quot;MIMO-MF&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">MimoMatchedFilter</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span>
    <span class="s2">&quot;M-ANMF-G-TYL&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">AdaptiveSonarDetector</span><span class="p">(</span>
        <span class="n">det</span><span class="o">.</span><span class="n">MNMFGlrt</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span> <span class="n">est</span><span class="o">.</span><span class="n">TwoArrayTylerEstimator</span><span class="p">(</span><span class="n">m</span><span class="p">)),</span>
    <span class="s2">&quot;M-ANMF-R-TYL&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">AdaptiveSonarDetector</span><span class="p">(</span>
        <span class="n">det</span><span class="o">.</span><span class="n">MNMFRao</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span> <span class="n">est</span><span class="o">.</span><span class="n">TwoArrayTylerEstimator</span><span class="p">(</span><span class="n">m</span><span class="p">)),</span>
    <span class="s2">&quot;M-ANMF-G-SCM&quot;</span><span class="p">:</span> <span class="k">lambda</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="n">det</span><span class="o">.</span><span class="n">AdaptiveSonarDetector</span><span class="p">(</span>
        <span class="n">det</span><span class="o">.</span><span class="n">MNMFGlrt</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P</span><span class="p">),</span> <span class="n">SCMEstimator</span><span class="p">()),</span>
<span class="p">}</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_build_detectors</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">backend_name</span><span class="o">=</span><span class="s2">&quot;numpy&quot;</span><span class="p">,</span> <span class="n">names</span><span class="o">=</span><span class="n">DEFAULT_DETECTORS</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Detectors steered to P_nominal -- never to the true direction of the cell.&quot;&quot;&quot;</span>
    <span class="n">dev</span> <span class="o">=</span> <span class="n">Device</span><span class="o">.</span><span class="n">from_str</span><span class="p">(</span><span class="n">backend_name</span><span class="p">)</span>
    <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span> <span class="o">=</span> <span class="n">to_device</span><span class="p">(</span><span class="n">M</span><span class="p">,</span> <span class="n">dev</span><span class="p">),</span> <span class="n">to_device</span><span class="p">(</span><span class="n">P_nominal</span><span class="p">,</span> <span class="n">dev</span><span class="p">)</span>
    <span class="k">return</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">_FACTORIES</span><span class="p">[</span><span class="n">name</span><span class="p">](</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">)</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">names</span><span class="p">}</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_cell_seeds</span><span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">,</span> <span class="n">c</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Primary and secondary seeds of chunk c in cell (i, j), disjoint across cells.</span>

<span class="sd">    The former scheme (seed + c + i*1e5 + j*1e3, secondary at +1e4) handed the</span>
<span class="sd">    secondary data of cell (i, j) to cell (i, j+10) as its primary data.</span>
<span class="sd">    &quot;&quot;&quot;</span>
    <span class="n">base</span> <span class="o">=</span> <span class="n">seed</span> <span class="o">+</span> <span class="mi">1_000_000</span> <span class="o">*</span> <span class="p">(</span><span class="n">i</span> <span class="o">*</span> <span class="n">n_ang</span> <span class="o">+</span> <span class="n">j</span><span class="p">)</span> <span class="o">+</span> <span class="n">c</span>
    <span class="k">return</span> <span class="n">base</span><span class="p">,</span> <span class="n">base</span> <span class="o">+</span> <span class="mi">500_000</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Pool worker: H0 trial chunk</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="k">def</span><span class="w"> </span><span class="nf">_worker_h0</span><span class="p">(</span><span class="n">args</span><span class="p">):</span>
    <span class="n">chunk_seed</span><span class="p">,</span> <span class="n">n</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">names</span> <span class="o">=</span> <span class="n">args</span>
    <span class="n">dets</span> <span class="o">=</span> <span class="n">_build_detectors</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="s2">&quot;numpy&quot;</span><span class="p">,</span> <span class="n">names</span><span class="p">)</span>
    <span class="n">x</span>    <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_sonar_data_h0</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">chunk_seed</span><span class="p">)</span>
    <span class="n">xsec</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_secondary_data</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">chunk_seed</span> <span class="o">+</span> <span class="mi">10000</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">smc</span><span class="o">.</span><span class="n">run_detectors</span><span class="p">(</span><span class="n">x</span><span class="p">,</span> <span class="n">dets</span><span class="p">,</span> <span class="n">X_secondary</span><span class="o">=</span><span class="n">xsec</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_run_pool_h0</span><span class="p">(</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">n_workers</span><span class="p">,</span>
                 <span class="n">names</span><span class="o">=</span><span class="n">DEFAULT_DETECTORS</span><span class="p">):</span>
    <span class="c1"># One task per worker — chunk_size is for GPU batching only.</span>
    <span class="n">n_w</span> <span class="o">=</span> <span class="n">n_workers</span> <span class="ow">or</span> <span class="n">os</span><span class="o">.</span><span class="n">cpu_count</span><span class="p">()</span> <span class="ow">or</span> <span class="mi">1</span>
    <span class="n">worker_chunk</span> <span class="o">=</span> <span class="n">math</span><span class="o">.</span><span class="n">ceil</span><span class="p">(</span><span class="n">n_trials</span> <span class="o">/</span> <span class="n">n_w</span><span class="p">)</span>
    <span class="n">c_starts</span><span class="p">,</span> <span class="n">chunk</span><span class="p">,</span> <span class="n">n_chunks</span> <span class="o">=</span> <span class="n">chunk_trial_ranges</span><span class="p">(</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">worker_chunk</span><span class="p">)</span>
    <span class="n">worker_args</span> <span class="o">=</span> <span class="p">[</span>
        <span class="p">(</span><span class="n">seed</span> <span class="o">+</span> <span class="n">c</span><span class="p">,</span> <span class="nb">min</span><span class="p">(</span><span class="n">chunk</span><span class="p">,</span> <span class="n">n_trials</span> <span class="o">-</span> <span class="n">c</span><span class="p">),</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">names</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">c</span> <span class="ow">in</span> <span class="n">c_starts</span>
    <span class="p">]</span>
    <span class="n">all_stats</span><span class="p">:</span> <span class="nb">list</span><span class="p">[</span><span class="nb">dict</span><span class="p">]</span> <span class="o">=</span> <span class="p">[]</span>

    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;H0: </span><span class="si">{</span><span class="n">n_trials</span><span class="si">}</span><span class="s2"> trials via Pool (</span><span class="si">{</span><span class="n">n_chunks</span><span class="si">}</span><span class="s2"> workers, ≤</span><span class="si">{</span><span class="n">chunk</span><span class="si">}</span><span class="s2"> trials each)...&quot;</span><span class="p">)</span>
    <span class="k">with</span> <span class="n">RichProgress</span><span class="p">(</span>
        <span class="n">TextColumn</span><span class="p">(</span><span class="s2">&quot;[progress.description]</span><span class="si">{task.description}</span><span class="s2">&quot;</span><span class="p">),</span>
        <span class="n">BarColumn</span><span class="p">(),</span>
        <span class="n">TextColumn</span><span class="p">(</span><span class="s2">&quot;</span><span class="si">{task.completed}</span><span class="s2">/</span><span class="si">{task.total}</span><span class="s2"> workers&quot;</span><span class="p">),</span>
        <span class="n">TimeElapsedColumn</span><span class="p">(),</span>
    <span class="p">)</span> <span class="k">as</span> <span class="n">progress</span><span class="p">:</span>
        <span class="n">task</span> <span class="o">=</span> <span class="n">progress</span><span class="o">.</span><span class="n">add_task</span><span class="p">(</span><span class="s2">&quot;[cyan]H0 trials (Pool)...&quot;</span><span class="p">,</span> <span class="n">total</span><span class="o">=</span><span class="n">n_chunks</span><span class="p">)</span>
        <span class="k">with</span> <span class="n">Pool</span><span class="p">(</span><span class="n">processes</span><span class="o">=</span><span class="n">n_workers</span><span class="p">)</span> <span class="k">as</span> <span class="n">pool</span><span class="p">:</span>
            <span class="k">for</span> <span class="n">result</span> <span class="ow">in</span> <span class="n">pool</span><span class="o">.</span><span class="n">imap_unordered</span><span class="p">(</span><span class="n">_worker_h0</span><span class="p">,</span> <span class="n">worker_args</span><span class="p">):</span>
                <span class="n">all_stats</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">result</span><span class="p">)</span>
                <span class="n">progress</span><span class="o">.</span><span class="n">advance</span><span class="p">(</span><span class="n">task</span><span class="p">)</span>

    <span class="k">return</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">([</span><span class="n">d</span><span class="p">[</span><span class="n">name</span><span class="p">]</span> <span class="k">for</span> <span class="n">d</span> <span class="ow">in</span> <span class="n">all_stats</span><span class="p">])</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">all_stats</span><span class="p">[</span><span class="mi">0</span><span class="p">]}</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Pool worker: H1 angle — one (theta1, theta2) cell per worker</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="k">def</span><span class="w"> </span><span class="nf">_worker_angle</span><span class="p">(</span><span class="n">args</span><span class="p">):</span>
    <span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">,</span> <span class="n">th1</span><span class="p">,</span> <span class="n">th2</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> \
        <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">thresholds</span> <span class="o">=</span> <span class="n">args</span>
    <span class="n">P_ij</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">make_steering_matrix</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="nb">float</span><span class="p">(</span><span class="n">th1</span><span class="p">),</span> <span class="nb">float</span><span class="p">(</span><span class="n">th2</span><span class="p">))</span>
    <span class="n">dets</span> <span class="o">=</span> <span class="n">_build_detectors</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="s2">&quot;numpy&quot;</span><span class="p">,</span> <span class="nb">tuple</span><span class="p">(</span><span class="n">thresholds</span><span class="p">))</span>
    <span class="n">h1_stats</span><span class="p">:</span> <span class="nb">dict</span><span class="p">[</span><span class="nb">str</span><span class="p">,</span> <span class="nb">list</span><span class="p">]</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="p">[]</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">dets</span><span class="p">}</span>
    <span class="n">c_starts</span><span class="p">,</span> <span class="n">chunk</span><span class="p">,</span> <span class="n">_</span> <span class="o">=</span> <span class="n">chunk_trial_ranges</span><span class="p">(</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">)</span>
    <span class="k">for</span> <span class="n">c</span> <span class="ow">in</span> <span class="n">c_starts</span><span class="p">:</span>
        <span class="n">n</span> <span class="o">=</span> <span class="nb">min</span><span class="p">(</span><span class="n">chunk</span><span class="p">,</span> <span class="n">n_trials</span> <span class="o">-</span> <span class="n">c</span><span class="p">)</span>
        <span class="n">s_x</span><span class="p">,</span> <span class="n">s_sec</span> <span class="o">=</span> <span class="n">_cell_seeds</span><span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">,</span> <span class="n">c</span><span class="p">)</span>
        <span class="n">x</span>    <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_sonar_data_h1</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_ij</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span>
                                           <span class="n">seed</span><span class="o">=</span><span class="n">s_x</span><span class="p">)</span>
        <span class="n">xsec</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_secondary_data</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">s_sec</span><span class="p">)</span>
        <span class="n">cs</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">run_detectors</span><span class="p">(</span><span class="n">x</span><span class="p">,</span> <span class="n">dets</span><span class="p">,</span> <span class="n">X_secondary</span><span class="o">=</span><span class="n">xsec</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">s</span> <span class="ow">in</span> <span class="n">cs</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
            <span class="n">h1_stats</span><span class="p">[</span><span class="n">name</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>
    <span class="n">h1_stats</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">(</span><span class="n">v</span><span class="p">)</span> <span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">v</span> <span class="ow">in</span> <span class="n">h1_stats</span><span class="o">.</span><span class="n">items</span><span class="p">()}</span>
    <span class="k">return</span> <span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">smc</span><span class="o">.</span><span class="n">empirical_pd</span><span class="p">(</span><span class="n">h1_stats</span><span class="p">[</span><span class="n">name</span><span class="p">],</span> <span class="n">thresholds</span><span class="p">[</span><span class="n">name</span><span class="p">])</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">dets</span><span class="p">}</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_run_pool_angles</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span>
                     <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">thresholds</span><span class="p">,</span> <span class="n">n_workers</span><span class="p">,</span>
                     <span class="n">storage_path</span><span class="o">=</span><span class="kc">None</span><span class="p">):</span>
    <span class="n">n_ang</span> <span class="o">=</span> <span class="nb">len</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">)</span>
    <span class="n">n_tasks</span> <span class="o">=</span> <span class="n">n_ang</span> <span class="o">*</span> <span class="n">n_ang</span>
    <span class="n">worker_args</span> <span class="o">=</span> <span class="p">[</span>
        <span class="p">(</span><span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">,</span> <span class="n">theta_grid</span><span class="p">[</span><span class="n">i</span><span class="p">],</span> <span class="n">theta_grid</span><span class="p">[</span><span class="n">j</span><span class="p">],</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">,</span>
         <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">thresholds</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">i</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">n_ang</span><span class="p">)</span> <span class="k">for</span> <span class="n">j</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">n_ang</span><span class="p">)</span>
    <span class="p">]</span>
    <span class="n">det_names</span> <span class="o">=</span> <span class="nb">list</span><span class="p">(</span><span class="n">thresholds</span><span class="o">.</span><span class="n">keys</span><span class="p">())</span>
    <span class="n">pd_maps</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">zeros</span><span class="p">((</span><span class="n">n_ang</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">))</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">det_names</span><span class="p">}</span>

    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;H1 angle grid: </span><span class="si">{</span><span class="n">n_ang</span><span class="si">}</span><span class="s2">×</span><span class="si">{</span><span class="n">n_ang</span><span class="si">}</span><span class="s2">=</span><span class="si">{</span><span class="n">n_tasks</span><span class="si">}</span><span class="s2"> cells via Pool...&quot;</span><span class="p">)</span>
    <span class="k">with</span> <span class="n">Progress</span><span class="p">(</span><span class="n">storage_path</span><span class="p">,</span> <span class="n">n_tasks</span><span class="p">,</span>
                  <span class="n">description</span><span class="o">=</span><span class="s2">&quot;Angle grid (Pool)&quot;</span><span class="p">,</span> <span class="n">unit</span><span class="o">=</span><span class="s2">&quot;cells&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">progress</span><span class="p">:</span>
        <span class="k">with</span> <span class="n">Pool</span><span class="p">(</span><span class="n">processes</span><span class="o">=</span><span class="n">n_workers</span><span class="p">)</span> <span class="k">as</span> <span class="n">pool</span><span class="p">:</span>
            <span class="k">for</span> <span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="n">pd_dict</span> <span class="ow">in</span> <span class="n">pool</span><span class="o">.</span><span class="n">imap_unordered</span><span class="p">(</span><span class="n">_worker_angle</span><span class="p">,</span> <span class="n">worker_args</span><span class="p">):</span>
                <span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">pd_val</span> <span class="ow">in</span> <span class="n">pd_dict</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
                    <span class="n">pd_maps</span><span class="p">[</span><span class="n">name</span><span class="p">][</span><span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">]</span> <span class="o">=</span> <span class="n">pd_val</span>
                <span class="n">progress</span><span class="o">.</span><span class="n">step</span><span class="p">()</span>

    <span class="k">return</span> <span class="n">pd_maps</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Batched path (non-numpy backends)</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="k">def</span><span class="w"> </span><span class="nf">_run_batched_h0</span><span class="p">(</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">,</span> <span class="n">backend</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span>
                    <span class="n">names</span><span class="o">=</span><span class="n">DEFAULT_DETECTORS</span><span class="p">):</span>
    <span class="n">dev</span> <span class="o">=</span> <span class="n">Device</span><span class="o">.</span><span class="n">from_str</span><span class="p">(</span><span class="n">backend</span><span class="p">)</span>
    <span class="n">dets</span> <span class="o">=</span> <span class="n">_build_detectors</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">backend</span><span class="p">,</span> <span class="n">names</span><span class="p">)</span>
    <span class="n">c_starts</span><span class="p">,</span> <span class="n">chunk</span><span class="p">,</span> <span class="n">n_chunks</span> <span class="o">=</span> <span class="n">chunk_trial_ranges</span><span class="p">(</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">)</span>
    <span class="n">all_stats</span><span class="p">:</span> <span class="nb">dict</span><span class="p">[</span><span class="nb">str</span><span class="p">,</span> <span class="nb">list</span><span class="p">]</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="p">[]</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">dets</span><span class="p">}</span>

    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;H0: </span><span class="si">{</span><span class="n">n_trials</span><span class="si">}</span><span class="s2"> trials on </span><span class="si">{</span><span class="n">backend</span><span class="si">}</span><span class="s2"> (</span><span class="si">{</span><span class="n">n_chunks</span><span class="si">}</span><span class="s2"> chunks of ≤</span><span class="si">{</span><span class="n">chunk</span><span class="si">}</span><span class="s2">)...&quot;</span><span class="p">)</span>
    <span class="k">with</span> <span class="n">RichProgress</span><span class="p">(</span>
        <span class="n">TextColumn</span><span class="p">(</span><span class="s2">&quot;[progress.description]</span><span class="si">{task.description}</span><span class="s2">&quot;</span><span class="p">),</span>
        <span class="n">BarColumn</span><span class="p">(),</span>
        <span class="n">TextColumn</span><span class="p">(</span><span class="s2">&quot;</span><span class="si">{task.completed}</span><span class="s2">/</span><span class="si">{task.total}</span><span class="s2"> chunks&quot;</span><span class="p">),</span>
        <span class="n">TimeElapsedColumn</span><span class="p">(),</span>
    <span class="p">)</span> <span class="k">as</span> <span class="n">progress</span><span class="p">:</span>
        <span class="n">task</span> <span class="o">=</span> <span class="n">progress</span><span class="o">.</span><span class="n">add_task</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;[cyan]H0 batched (</span><span class="si">{</span><span class="n">backend</span><span class="si">}</span><span class="s2">)...&quot;</span><span class="p">,</span> <span class="n">total</span><span class="o">=</span><span class="n">n_chunks</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">c</span> <span class="ow">in</span> <span class="n">c_starts</span><span class="p">:</span>
            <span class="n">n</span> <span class="o">=</span> <span class="nb">min</span><span class="p">(</span><span class="n">chunk</span><span class="p">,</span> <span class="n">n_trials</span> <span class="o">-</span> <span class="n">c</span><span class="p">)</span>
            <span class="n">x</span>    <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_sonar_data_h0</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span> <span class="o">+</span> <span class="n">c</span><span class="p">)</span>
            <span class="n">xsec</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_secondary_data</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span> <span class="o">+</span> <span class="n">c</span> <span class="o">+</span> <span class="mi">10000</span><span class="p">)</span>
            <span class="n">cs</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">run_detectors</span><span class="p">(</span><span class="n">to_device</span><span class="p">(</span><span class="n">x</span><span class="p">,</span> <span class="n">dev</span><span class="p">),</span> <span class="n">dets</span><span class="p">,</span>
                                   <span class="n">X_secondary</span><span class="o">=</span><span class="n">to_device</span><span class="p">(</span><span class="n">xsec</span><span class="p">,</span> <span class="n">dev</span><span class="p">))</span>
            <span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">s</span> <span class="ow">in</span> <span class="n">cs</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
                <span class="n">all_stats</span><span class="p">[</span><span class="n">name</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>
            <span class="n">maybe_empty_cache</span><span class="p">(</span><span class="n">backend</span><span class="p">)</span>
            <span class="n">progress</span><span class="o">.</span><span class="n">advance</span><span class="p">(</span><span class="n">task</span><span class="p">)</span>

    <span class="k">return</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">(</span><span class="n">v</span><span class="p">)</span> <span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">v</span> <span class="ow">in</span> <span class="n">all_stats</span><span class="o">.</span><span class="n">items</span><span class="p">()}</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_run_batched_angles</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">,</span> <span class="n">backend</span><span class="p">,</span>
                        <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">thresholds</span><span class="p">):</span>
    <span class="n">dev</span> <span class="o">=</span> <span class="n">Device</span><span class="o">.</span><span class="n">from_str</span><span class="p">(</span><span class="n">backend</span><span class="p">)</span>
    <span class="n">n_ang</span> <span class="o">=</span> <span class="nb">len</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">)</span>
    <span class="n">det_names</span> <span class="o">=</span> <span class="nb">list</span><span class="p">(</span><span class="n">thresholds</span><span class="o">.</span><span class="n">keys</span><span class="p">())</span>
    <span class="n">pd_maps</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">zeros</span><span class="p">((</span><span class="n">n_ang</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">))</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">det_names</span><span class="p">}</span>
    <span class="n">c_starts</span><span class="p">,</span> <span class="n">chunk</span><span class="p">,</span> <span class="n">_</span> <span class="o">=</span> <span class="n">chunk_trial_ranges</span><span class="p">(</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">chunk_size</span><span class="p">)</span>
    <span class="c1"># Steered to the nominal direction once for all cells. Building them with</span>
    <span class="c1"># P_ij, as before, matched every detector to the true direction: a flat map.</span>
    <span class="n">dets</span> <span class="o">=</span> <span class="n">_build_detectors</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">backend</span><span class="p">,</span> <span class="nb">tuple</span><span class="p">(</span><span class="n">det_names</span><span class="p">))</span>

    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;H1 angle grid: </span><span class="si">{</span><span class="n">n_ang</span><span class="si">}</span><span class="s2">×</span><span class="si">{</span><span class="n">n_ang</span><span class="si">}</span><span class="s2"> cells on </span><span class="si">{</span><span class="n">backend</span><span class="si">}</span><span class="s2">...&quot;</span><span class="p">)</span>
    <span class="k">with</span> <span class="n">RichProgress</span><span class="p">(</span>
        <span class="n">TextColumn</span><span class="p">(</span><span class="s2">&quot;[progress.description]</span><span class="si">{task.description}</span><span class="s2">&quot;</span><span class="p">),</span>
        <span class="n">BarColumn</span><span class="p">(),</span>
        <span class="n">TextColumn</span><span class="p">(</span><span class="s2">&quot;</span><span class="si">{task.completed}</span><span class="s2">/</span><span class="si">{task.total}</span><span class="s2"> cells&quot;</span><span class="p">),</span>
        <span class="n">TimeElapsedColumn</span><span class="p">(),</span>
    <span class="p">)</span> <span class="k">as</span> <span class="n">progress</span><span class="p">:</span>
        <span class="n">task</span> <span class="o">=</span> <span class="n">progress</span><span class="o">.</span><span class="n">add_task</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;[green]Angle grid (</span><span class="si">{</span><span class="n">backend</span><span class="si">}</span><span class="s2">)...&quot;</span><span class="p">,</span> <span class="n">total</span><span class="o">=</span><span class="n">n_ang</span> <span class="o">*</span> <span class="n">n_ang</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">i</span><span class="p">,</span> <span class="n">th1</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">):</span>
            <span class="k">for</span> <span class="n">j</span><span class="p">,</span> <span class="n">th2</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">):</span>
                <span class="n">P_ij</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">make_steering_matrix</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="nb">float</span><span class="p">(</span><span class="n">th1</span><span class="p">),</span> <span class="nb">float</span><span class="p">(</span><span class="n">th2</span><span class="p">))</span>
                <span class="n">h1_stats</span><span class="p">:</span> <span class="nb">dict</span><span class="p">[</span><span class="nb">str</span><span class="p">,</span> <span class="nb">list</span><span class="p">]</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="p">[]</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">dets</span><span class="p">}</span>
                <span class="k">for</span> <span class="n">c</span> <span class="ow">in</span> <span class="n">c_starts</span><span class="p">:</span>
                    <span class="n">n</span> <span class="o">=</span> <span class="nb">min</span><span class="p">(</span><span class="n">chunk</span><span class="p">,</span> <span class="n">n_trials</span> <span class="o">-</span> <span class="n">c</span><span class="p">)</span>
                    <span class="n">s_x</span><span class="p">,</span> <span class="n">s_sec</span> <span class="o">=</span> <span class="n">_cell_seeds</span><span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">,</span> <span class="n">n_ang</span><span class="p">,</span> <span class="n">c</span><span class="p">)</span>
                    <span class="n">x</span>    <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_sonar_data_h1</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_ij</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span>
                                                       <span class="n">seed</span><span class="o">=</span><span class="n">s_x</span><span class="p">)</span>
                    <span class="n">xsec</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">generate_secondary_data</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">s_sec</span><span class="p">)</span>
                    <span class="n">cs</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">run_detectors</span><span class="p">(</span><span class="n">to_device</span><span class="p">(</span><span class="n">x</span><span class="p">,</span> <span class="n">dev</span><span class="p">),</span> <span class="n">dets</span><span class="p">,</span>
                                           <span class="n">X_secondary</span><span class="o">=</span><span class="n">to_device</span><span class="p">(</span><span class="n">xsec</span><span class="p">,</span> <span class="n">dev</span><span class="p">))</span>
                    <span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">s</span> <span class="ow">in</span> <span class="n">cs</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
                        <span class="n">h1_stats</span><span class="p">[</span><span class="n">name</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>
                    <span class="n">maybe_empty_cache</span><span class="p">(</span><span class="n">backend</span><span class="p">)</span>
                <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">det_names</span><span class="p">:</span>
                    <span class="n">s_h1</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">(</span><span class="n">h1_stats</span><span class="p">[</span><span class="n">name</span><span class="p">])</span>
                    <span class="n">pd_maps</span><span class="p">[</span><span class="n">name</span><span class="p">][</span><span class="n">i</span><span class="p">,</span> <span class="n">j</span><span class="p">]</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">empirical_pd</span><span class="p">(</span><span class="n">s_h1</span><span class="p">,</span> <span class="n">thresholds</span><span class="p">[</span><span class="n">name</span><span class="p">])</span>
                <span class="n">progress</span><span class="o">.</span><span class="n">advance</span><span class="p">(</span><span class="n">task</span><span class="p">)</span>

    <span class="k">return</span> <span class="n">pd_maps</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Entry point</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="k">def</span><span class="w"> </span><span class="nf">main</span><span class="p">():</span>
    <span class="n">parser</span> <span class="o">=</span> <span class="n">make_mc_parser</span><span class="p">(</span><span class="vm">__doc__</span><span class="p">)</span>
    <span class="n">smc</span><span class="o">.</span><span class="n">add_mc_args</span><span class="p">(</span><span class="n">parser</span><span class="p">)</span>
    <span class="n">smc</span><span class="o">.</span><span class="n">add_angle_args</span><span class="p">(</span><span class="n">parser</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-trials-h0&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">1000</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Trials for H0 threshold calibration (default 1000).&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--chunk-size&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="n">_CHUNK</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="sa">f</span><span class="s2">&quot;Trials per worker chunk (numpy/Pool) or per GPU memory batch (non-numpy). &quot;</span>
             <span class="sa">f</span><span class="s2">&quot;Default </span><span class="si">{</span><span class="n">_CHUNK</span><span class="si">}</span><span class="s2">.&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--detectors&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;,&quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">DEFAULT_DETECTORS</span><span class="p">),</span>
        <span class="n">help</span><span class="o">=</span><span class="sa">f</span><span class="s2">&quot;Comma-separated detectors among </span><span class="si">{</span><span class="nb">sorted</span><span class="p">(</span><span class="n">_FACTORIES</span><span class="p">)</span><span class="si">}</span><span class="s2"> &quot;</span>
             <span class="sa">f</span><span class="s2">&quot;(default </span><span class="si">{</span><span class="s1">&#39;,&#39;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">DEFAULT_DETECTORS</span><span class="p">)</span><span class="si">}</span><span class="s2">).&quot;</span><span class="p">)</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>
    <span class="n">names</span> <span class="o">=</span> <span class="nb">tuple</span><span class="p">(</span><span class="n">d</span><span class="o">.</span><span class="n">strip</span><span class="p">()</span> <span class="k">for</span> <span class="n">d</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">detectors</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;,&quot;</span><span class="p">)</span> <span class="k">if</span> <span class="n">d</span><span class="o">.</span><span class="n">strip</span><span class="p">())</span>
    <span class="n">unknown</span> <span class="o">=</span> <span class="p">[</span><span class="n">d</span> <span class="k">for</span> <span class="n">d</span> <span class="ow">in</span> <span class="n">names</span> <span class="k">if</span> <span class="n">d</span> <span class="ow">not</span> <span class="ow">in</span> <span class="n">_FACTORIES</span><span class="p">]</span>
    <span class="k">if</span> <span class="n">unknown</span><span class="p">:</span>
        <span class="n">parser</span><span class="o">.</span><span class="n">error</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;unknown detectors </span><span class="si">{</span><span class="n">unknown</span><span class="si">}</span><span class="s2">; choose among </span><span class="si">{</span><span class="nb">sorted</span><span class="p">(</span><span class="n">_FACTORIES</span><span class="p">)</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">debug</span><span class="p">:</span>
        <span class="n">smc</span><span class="o">.</span><span class="n">apply_debug</span><span class="p">(</span><span class="n">args</span><span class="p">,</span> <span class="n">logger</span><span class="p">,</span> <span class="n">n_trials_h0</span><span class="o">=</span><span class="mi">200</span><span class="p">,</span> <span class="n">n_trials</span><span class="o">=</span><span class="mi">200</span><span class="p">,</span> <span class="n">n_theta</span><span class="o">=</span><span class="mi">7</span><span class="p">)</span>

    <span class="n">logging</span><span class="o">.</span><span class="n">basicConfig</span><span class="p">(</span><span class="n">level</span><span class="o">=</span><span class="n">logging</span><span class="o">.</span><span class="n">INFO</span><span class="p">,</span> <span class="nb">format</span><span class="o">=</span><span class="s2">&quot;</span><span class="si">%(levelname)s</span><span class="s2"> </span><span class="si">%(message)s</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="n">m</span> <span class="o">=</span> <span class="n">args</span><span class="o">.</span><span class="n">m</span>
    <span class="n">K</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">resolve_K</span><span class="p">(</span><span class="n">args</span><span class="p">)</span>
    <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">clutter_params</span><span class="p">(</span><span class="n">args</span><span class="p">)</span>

    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;Sonar PD-vs-angle: m=</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">, K=</span><span class="si">{</span><span class="n">K</span><span class="si">}</span><span class="s2">, clutter=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">clutter</span><span class="si">}</span><span class="s2">, &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;snr=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="si">}</span><span class="s2"> dB, n_angles=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_theta</span><span class="si">}</span><span class="s2">×</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_theta</span><span class="si">}</span><span class="s2">, &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;n_trials=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials</span><span class="si">}</span><span class="s2">, backend=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">backend</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="n">M</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">make_sonar_covariance</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">beta</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">rho1</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">rho2</span><span class="p">)</span>
    <span class="n">P_nominal</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">make_steering_matrix</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">theta1</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">theta2</span><span class="p">)</span>

    <span class="c1"># Calibrate thresholds from H0 (nominal steering, no signal)</span>
    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="s2">&quot;Calibrating thresholds from H0...&quot;</span><span class="p">)</span>
    <span class="n">stats_h0</span><span class="p">,</span> <span class="n">t_h0</span> <span class="o">=</span> <span class="n">timed_run</span><span class="p">(</span>
        <span class="n">args</span><span class="p">,</span>
        <span class="k">lambda</span><span class="p">:</span> <span class="n">_run_pool_h0</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials_h0</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">chunk_size</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span>
                             <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_workers</span><span class="p">,</span> <span class="n">names</span><span class="p">),</span>
        <span class="k">lambda</span><span class="p">:</span> <span class="n">_run_batched_h0</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials_h0</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">chunk_size</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">backend</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span>
                                <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">,</span> <span class="n">names</span><span class="p">),</span>
    <span class="p">)</span>
    <span class="n">thresholds</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="n">smc</span><span class="o">.</span><span class="n">threshold_at_pfa</span><span class="p">(</span><span class="n">stats_h0</span><span class="p">[</span><span class="n">name</span><span class="p">],</span> <span class="n">args</span><span class="o">.</span><span class="n">pfa</span><span class="p">)</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">stats_h0</span><span class="p">}</span>
    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;Thresholds: </span><span class="si">{</span><span class="w"> </span><span class="p">{</span><span class="n">k</span><span class="p">:</span><span class="w"> </span><span class="sa">f</span><span class="s1">&#39;</span><span class="si">{</span><span class="n">v</span><span class="si">:</span><span class="s1">.4f</span><span class="si">}</span><span class="s1">&#39;</span><span class="w"> </span><span class="k">for</span><span class="w"> </span><span class="n">k</span><span class="p">,</span><span class="w"> </span><span class="n">v</span><span class="w"> </span><span class="ow">in</span><span class="w"> </span><span class="n">thresholds</span><span class="o">.</span><span class="n">items</span><span class="p">()}</span><span class="w"> </span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="c1"># Signal amplitude for fixed SNR</span>
    <span class="n">_</span><span class="p">,</span> <span class="n">alphas</span> <span class="o">=</span> <span class="n">sim</span><span class="o">.</span><span class="n">snr_alpha_sweep</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span>
                                    <span class="n">snr_min_db</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="p">,</span> <span class="n">snr_max_db</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="p">,</span> <span class="n">n_snr</span><span class="o">=</span><span class="mi">1</span><span class="p">)</span>
    <span class="n">alpha_fixed</span> <span class="o">=</span> <span class="nb">float</span><span class="p">(</span><span class="n">alphas</span><span class="p">[</span><span class="mi">0</span><span class="p">])</span>
    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;Alpha for SNR=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="si">}</span><span class="s2"> dB: </span><span class="si">{</span><span class="n">alpha_fixed</span><span class="si">:</span><span class="s2">.6f</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="n">theta_grid</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linspace</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">theta_min</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">theta_max</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_theta</span><span class="p">)</span>

    <span class="c1"># H1 angle grid</span>
    <span class="n">pd_maps</span><span class="p">,</span> <span class="n">t_h1</span> <span class="o">=</span> <span class="n">timed_run</span><span class="p">(</span>
        <span class="n">args</span><span class="p">,</span>
        <span class="k">lambda</span><span class="p">:</span> <span class="n">_run_pool_angles</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">chunk_size</span><span class="p">,</span>
                                 <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span>
                                 <span class="n">args</span><span class="o">.</span><span class="n">seed</span> <span class="o">+</span> <span class="mi">10</span><span class="o">**</span><span class="mi">9</span><span class="p">,</span> <span class="n">thresholds</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_workers</span><span class="p">,</span>
                                 <span class="n">args</span><span class="o">.</span><span class="n">export_path</span><span class="p">),</span>
        <span class="k">lambda</span><span class="p">:</span> <span class="n">_run_batched_angles</span><span class="p">(</span><span class="n">theta_grid</span><span class="p">,</span> <span class="n">alpha_fixed</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_trials</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">chunk_size</span><span class="p">,</span>
                                    <span class="n">args</span><span class="o">.</span><span class="n">backend</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">K</span><span class="p">,</span> <span class="n">M</span><span class="p">,</span> <span class="n">P_nominal</span><span class="p">,</span> <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span><span class="p">,</span>
                                    <span class="n">args</span><span class="o">.</span><span class="n">seed</span> <span class="o">+</span> <span class="mi">10</span><span class="o">**</span><span class="mi">9</span><span class="p">,</span> <span class="n">thresholds</span><span class="p">),</span>
    <span class="p">)</span>

    <span class="n">elapsed</span> <span class="o">=</span> <span class="n">t_h0</span> <span class="o">+</span> <span class="n">t_h1</span>
    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;Done in </span><span class="si">{</span><span class="n">elapsed</span><span class="si">:</span><span class="s2">.1f</span><span class="si">}</span><span class="s2">s (H0: </span><span class="si">{</span><span class="n">t_h0</span><span class="si">:</span><span class="s2">.1f</span><span class="si">}</span><span class="s2">s, H1: </span><span class="si">{</span><span class="n">t_h1</span><span class="si">:</span><span class="s2">.1f</span><span class="si">}</span><span class="s2">s)&quot;</span><span class="p">)</span>

    <span class="n">detector_names</span> <span class="o">=</span> <span class="nb">list</span><span class="p">(</span><span class="n">pd_maps</span><span class="o">.</span><span class="n">keys</span><span class="p">())</span>
    <span class="n">export_stats</span> <span class="o">=</span> <span class="p">{</span>
        <span class="s2">&quot;theta_grid&quot;</span><span class="p">:</span>     <span class="n">theta_grid</span><span class="p">,</span>
        <span class="s2">&quot;detector_names&quot;</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">detector_names</span><span class="p">),</span>
        <span class="s2">&quot;snr_db&quot;</span><span class="p">:</span>         <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="p">]),</span>
    <span class="p">}</span>
    <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">detector_names</span><span class="p">:</span>
        <span class="n">export_stats</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;pd_map_</span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">pd_maps</span><span class="p">[</span><span class="n">name</span><span class="p">]</span>

    <span class="n">clutter_tag</span> <span class="o">=</span> <span class="n">args</span><span class="o">.</span><span class="n">clutter</span> <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">clutter</span> <span class="o">==</span> <span class="s2">&quot;gaussian&quot;</span> <span class="k">else</span> <span class="sa">f</span><span class="s2">&quot;k_nu</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">nu</span><span class="si">}</span><span class="s2">&quot;</span>
    <span class="n">stem_tag</span> <span class="o">=</span> <span class="sa">f</span><span class="s2">&quot;m</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">_K</span><span class="si">{</span><span class="n">K</span><span class="si">}</span><span class="s2">_</span><span class="si">{</span><span class="n">clutter_tag</span><span class="si">}</span><span class="s2">_snr</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="si">:</span><span class="s2">.0f</span><span class="si">}</span><span class="s2">dB_n</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials</span><span class="si">}</span><span class="s2">&quot;</span>

    <span class="n">exporter</span> <span class="o">=</span> <span class="n">MCResultExporter</span><span class="p">(</span><span class="n">args</span><span class="p">,</span> <span class="n">Path</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">export_path</span><span class="p">),</span> <span class="n">stem_tag</span><span class="p">,</span>
                                <span class="n">plot_template</span><span class="o">=</span><span class="n">smc</span><span class="o">.</span><span class="n">_MC_PD_ANGLE_TEMPLATE</span><span class="p">)</span>
    <span class="n">title</span> <span class="o">=</span> <span class="p">(</span><span class="sa">f</span><span class="s2">&quot;PD angle map — sonar (m=</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">, K=</span><span class="si">{</span><span class="n">K</span><span class="si">}</span><span class="s2">, </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">clutter</span><span class="si">}</span><span class="s2">, SNR=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">snr_db</span><span class="si">}</span><span class="s2"> dB)&quot;</span><span class="p">)</span>
    <span class="n">exporter</span><span class="o">.</span><span class="n">save</span><span class="p">(</span><span class="n">export_stats</span><span class="p">,</span> <span class="s2">&quot;sonar_pd_angle&quot;</span><span class="p">,</span> <span class="n">elapsed</span><span class="p">,</span> <span class="n">title</span><span class="p">)</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">main</span><span class="p">()</span>
</pre></div>

</div>
</details>

## Parameters

<div class="params">
<div class="param">
<div class="param-head">
<span class="param-flag">--n-trials-h0</span><span class="param-type">int</span><span class="param-default">default <b>1000</b></span>
</div>
<p class="param-help">Trials for H0 threshold calibration (default 1000).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--chunk-size</span><span class="param-type">int</span><span class="param-default">default <b>_CHUNK</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--detectors</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--theta-min</span><span class="param-type">float</span><span class="param-default">default <b>-75.0</b></span>
</div>
<p class="param-help">Minimum steering angle for grid (default -75).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--theta-max</span><span class="param-type">float</span><span class="param-default">default <b>75.0</b></span>
</div>
<p class="param-help">Maximum steering angle for grid (default 75).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-theta</span><span class="param-type">int</span><span class="param-default">default <b>51</b></span>
</div>
<p class="param-help">Number of angles per dimension (default 51).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--snr-db</span><span class="param-type">float</span><span class="param-default">default <b>-12.0</b></span>
</div>
<p class="param-help">Fixed SNR in dB for PD-vs-angle map (default -12).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--m</span><span class="param-type">int</span><span class="param-default">default <b>64</b></span>
</div>
<p class="param-help">Per-array dimension (total = 2m, default 64).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--beta</span><span class="param-type">float</span><span class="param-default">default <b>0.0003</b></span>
</div>
<p class="param-help">Covariance scale factor beta (default 3e-4).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--rho1</span><span class="param-type">float</span><span class="param-default">default <b>0.4</b></span>
</div>
<p class="param-help">Array-1 correlation coefficient rho1 (default 0.4).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--rho2</span><span class="param-type">float</span><span class="param-default">default <b>0.9</b></span>
</div>
<p class="param-help">Array-2 correlation coefficient rho2 (default 0.9).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--K</span><span class="param-type">int</span>
</div>
<p class="param-help">Secondary data size K (default = 2*2m = 4m).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--theta1</span><span class="param-type">float</span><span class="param-default">default <b>45.0</b></span>
</div>
<p class="param-help">Array-1 steering angle in degrees (default 45).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--theta2</span><span class="param-type">float</span><span class="param-default">default <b>45.0</b></span>
</div>
<p class="param-help">Array-2 steering angle in degrees (default 45).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--gaussian</span><span class="param-default">default <b>gaussian</b></span>
</div>
<p class="param-help">Gaussian clutter (default).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--k-dist</span>
</div>
<p class="param-help">K-distributed clutter.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--nu</span><span class="param-type">float</span><span class="param-default">default <b>0.5</b></span>
</div>
<p class="param-help">K-distribution shape parameter nu (default 0.5).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--snr-min</span><span class="param-type">float</span><span class="param-default">default <b>-25.0</b></span>
</div>
<p class="param-help">Minimum SNR in dB (default -25).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--snr-max</span><span class="param-type">float</span><span class="param-default">default <b>5.0</b></span>
</div>
<p class="param-help">Maximum SNR in dB (default 5).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-snr</span><span class="param-type">int</span><span class="param-default">default <b>150</b></span>
</div>
<p class="param-help">Number of SNR values (default 150).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--pfa</span><span class="param-type">float</span><span class="param-default">default <b>0.01</b></span>
</div>
<p class="param-help">Nominal PFA for PD curves (default 1e-2).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--debug</span><span class="param-type">flag</span>
</div>
<p class="param-help">Tiny configuration, to validate the pipeline in seconds. Results are NOT publication grade: see apply_debug for what is reduced.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-trials</span><span class="param-type">int</span><span class="param-default">default <b>10000</b></span>
</div>
<p class="param-help">Number of Monte-Carlo trials (default 10000).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--seed</span><span class="param-type">int</span><span class="param-default">default <b>42</b></span>
</div>
<p class="param-help">RNG seed for data generation (default 42).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--backend</span><span class="param-type">str</span><span class="param-default">default <b>numpy</b></span>
</div>
<p class="param-help">Compute backend. numpy → multiprocessing.Pool (one worker per trial); all others → trials stacked in leading batch dimension (default numpy).</p><p class="param-choices">choices: numpy, torch-cpu, torch-cuda, torch-mps, jax-cpu, jax-cuda, jax-metal, cupy</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-workers</span><span class="param-type">int</span>
</div>
<p class="param-help">Pool workers for numpy backend (default: os.cpu_count()).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--export</span><span class="param-default">default <b>True</b></span>
</div>
<p class="param-help">Save .npz results + provenance sidecar + plot script (default: True).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--storage-path</span><span class="param-alias">--storage_path</span><span class="param-alias">--export-path</span><span class="param-type">str</span><span class="param-default">default <b>./exports</b></span>
</div>
<p class="param-help">Directory for exported results; --storage-path is the qanat alias (default: ./exports).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--show-interactive</span><span class="param-type">flag</span>
</div>
<p class="param-help">Display figures interactively at the end of the simulation.</p>
</div>
</div>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sonar_pd_angle.json" data-title="sonar_pd_angle"></div>
<details class="exp-params" open>
<summary>parameters · pd-angle</summary>
<div class="exp-log-text">--n-trials 1000
--seed 42
--backend numpy
--m 64
--beta 0.0003
--rho1 0.4
--rho2 0.9
--theta1 45.0
--theta2 45.0
--k-dist gaussian
--nu 0.5
--snr-min -25.0
--snr-max 5.0
--n-snr 150
--pfa 0.01
--theta-min 40.0
--theta-max 50.0
--n-theta 101
--snr-db -5.0
--n-trials-h0 20000
--chunk-size 200
--detectors SA-1,SA-2,M-NMF-G,M-NMF-R

commit a5d445d + uncommitted changes · 2026-12-07</div>
</details>
</div>

## Config

`2-detection/experiments/sonar/sonar_pd_angle.yaml`

<a class="back-link" href="../../chapters/2-detection/">← All experiments in 2 · Detection</a>
