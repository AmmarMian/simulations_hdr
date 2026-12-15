<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/2-detection/">2 · Detection</a>
<span class="sep">/</span>
<span class="here">sonar_fls_pd_snr</span>
</nav>

# sonar_fls_pd_snr

MC detection probability vs SNR, multi-ping FLS (JOE26) — single-ping ANMF, multi-ping ANMF with unstructured Tyler and with the Kronecker+Toeplitz estimator, at several numbers of secondary data

**Tags:** `sonar`  `detection`  `monte-carlo`  `pd-snr`  `kronecker`

## Run

```sh
uv run python 2-detection/sonar_experiments/mc_simulations/mc_fls_pd_snr.py
```

<span class="marginnote">
  <span class="mn-label">Run · fls-pd-rsb</span>
  <code>--n-trials 10000</code><br>
  <code>--seed 42</code><br>
  <code>--backend numpy</code><br>
  <code>--m 64</code><br>
  <code>--P 5</code><br>
  <code>--rho-a 0.1</code><br>
  <code>--rho-b 0.6</code><br>
  <code>--b-phase-sign -1</code><br>
  <code>--theta 28.9</code><br>
  <code>--d-over-lambda 0.55</code><br>
  <code>--n-secondary 128 640</code><br>
  <code>--k-dist k</code><br>
  <code>--nu 0.5</code><br>
  <code>--snr-min -40.0</code><br>
  <code>--snr-max 0.0</code><br>
  <code>--n-snr 41</code><br>
  <code>--pfa 0.01</code><br>
  <code>--n-trials-h0 10000</code><br>
  <code>--n-trials-h1 2000</code><br>
  <code>--batch 1</code><br>
  <code>--tol 0.0001</code><br>
  <code>--iter-max 100</code><br>
  <code>--inner-iter 5</code><br>
  <span class="mn-date">8727b4a + uncommitted changes · 2026-12-09</span>
</span>


<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/2-detection/sonar_experiments/mc_simulations/mc_fls_pd_snr.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">205 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">2-detection/sonar_experiments/mc_simulations/mc_fls_pd_snr.py</p>
<div class="highlight"><pre><span></span><span class="ch">#!/usr/bin/env python</span>
<span class="sd">&quot;&quot;&quot;MC detection probability vs SNR, multi-ping forward-looking sonar (JOE26).</span>

<span class="sd">Compares, at a fixed nominal PFA and for several numbers N of secondary data:</span>

<span class="sd">  NMF-P5       multi-ping NMF, Sigma known (reference)</span>
<span class="sd">  ANMF-P5-KT   multi-ping ANMF, Kronecker + Toeplitz Tyler estimator</span>
<span class="sd">  ANMF-P5-TYL  multi-ping ANMF, unstructured Tyler (needs N &gt;= mP)</span>
<span class="sd">  ANMF-P1-TYL  single-ping ANMF on ping 1, Tyler (needs N &gt;= m)</span>

<span class="sd">A detector whose estimator is not defined at a given N is skipped there and</span>
<span class="sd">stored as NaN: that absence is the point of the small-N panel.</span>

<span class="sd">Common random numbers: every H1 trial draws one set of secondary data, one</span>
<span class="sd">estimate and one clutter vector, and evaluates the statistic for the whole SNR</span>
<span class="sd">grid (hdrlib.sonar.fls.anmf_snr_sweep). The H1 cost is n_trials_h1 estimates,</span>
<span class="sd">not n_trials_h1 x n_snr, and the curves carry no point-to-point jitter.</span>

<span class="sd">numpy backend only (multiprocessing.Pool over trial chunks).</span>
<span class="sd">&quot;&quot;&quot;</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">__future__</span><span class="w"> </span><span class="kn">import</span> <span class="n">annotations</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">logging</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">time</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">multiprocessing</span><span class="w"> </span><span class="kn">import</span> <span class="n">Pool</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">pathlib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Path</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.estimation</span><span class="w"> </span><span class="kn">import</span> <span class="n">TylerEstimator</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.mc</span><span class="w"> </span><span class="kn">import</span> <span class="n">MCResultExporter</span><span class="p">,</span> <span class="n">Progress</span><span class="p">,</span> <span class="n">add_mc_base_args</span><span class="p">,</span> <span class="n">make_mc_parser</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.sonar</span><span class="w"> </span><span class="kn">import</span> <span class="n">fls</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.sonar</span><span class="w"> </span><span class="kn">import</span> <span class="n">mc</span> <span class="k">as</span> <span class="n">smc</span>

<span class="n">logger</span> <span class="o">=</span> <span class="n">logging</span><span class="o">.</span><span class="n">getLogger</span><span class="p">(</span><span class="vm">__name__</span><span class="p">)</span>

<span class="n">DETECTORS</span> <span class="o">=</span> <span class="p">(</span><span class="s2">&quot;NMF-P5&quot;</span><span class="p">,</span> <span class="s2">&quot;ANMF-P5-KT&quot;</span><span class="p">,</span> <span class="s2">&quot;ANMF-P5-TYL&quot;</span><span class="p">,</span> <span class="s2">&quot;ANMF-P1-TYL&quot;</span><span class="p">)</span>
<span class="n">_TASK_TRIALS</span> <span class="o">=</span> <span class="mi">40</span>     <span class="c1"># trials per Pool task (load balancing)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_defined</span><span class="p">(</span><span class="n">name</span><span class="p">:</span> <span class="nb">str</span><span class="p">,</span> <span class="n">N</span><span class="p">:</span> <span class="nb">int</span><span class="p">,</span> <span class="n">m</span><span class="p">:</span> <span class="nb">int</span><span class="p">,</span> <span class="n">P</span><span class="p">:</span> <span class="nb">int</span><span class="p">)</span> <span class="o">-&gt;</span> <span class="nb">bool</span><span class="p">:</span>
    <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;ANMF-P5-TYL&quot;</span><span class="p">:</span>
        <span class="k">return</span> <span class="n">N</span> <span class="o">&gt;=</span> <span class="n">m</span> <span class="o">*</span> <span class="n">P</span>
    <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;ANMF-P1-TYL&quot;</span><span class="p">:</span>
        <span class="k">return</span> <span class="n">N</span> <span class="o">&gt;=</span> <span class="n">m</span>
    <span class="k">return</span> <span class="kc">True</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_seed</span><span class="p">(</span><span class="o">*</span><span class="n">key</span><span class="p">)</span> <span class="o">-&gt;</span> <span class="nb">int</span><span class="p">:</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Independent stream per (seed, N, phase, task, role).&quot;&quot;&quot;</span>
    <span class="k">return</span> <span class="nb">int</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">random</span><span class="o">.</span><span class="n">SeedSequence</span><span class="p">(</span><span class="nb">list</span><span class="p">(</span><span class="n">key</span><span class="p">))</span><span class="o">.</span><span class="n">generate_state</span><span class="p">(</span><span class="mi">1</span><span class="p">)[</span><span class="mi">0</span><span class="p">])</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Pool worker: one chunk of trials, all detectors, whole SNR grid</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="k">def</span><span class="w"> </span><span class="nf">_worker</span><span class="p">(</span><span class="n">task</span><span class="p">):</span>
    <span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="n">phase</span><span class="p">,</span> <span class="n">idx</span><span class="p">,</span> <span class="n">n</span><span class="p">,</span> <span class="n">cfg</span><span class="p">,</span> <span class="n">alphas</span><span class="p">)</span> <span class="o">=</span> <span class="n">task</span>
    <span class="n">m</span><span class="p">,</span> <span class="n">P</span> <span class="o">=</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;m&quot;</span><span class="p">],</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;P&quot;</span><span class="p">]</span>
    <span class="n">A</span><span class="p">,</span> <span class="n">B</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">make_fls_covariance</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">P</span><span class="p">,</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;rho_a&quot;</span><span class="p">],</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;rho_b&quot;</span><span class="p">],</span>
                                   <span class="n">b_phase_sign</span><span class="o">=</span><span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;b_phase_sign&quot;</span><span class="p">])</span>
    <span class="n">s</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">fls_steering</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">P</span><span class="p">,</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;theta&quot;</span><span class="p">],</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;d_over_lambda&quot;</span><span class="p">])</span>
    <span class="n">s1</span> <span class="o">=</span> <span class="n">s</span><span class="p">[:</span><span class="n">m</span><span class="p">]</span>
    <span class="n">Si_true</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">kron_inverse</span><span class="p">(</span><span class="n">A</span><span class="p">,</span> <span class="n">B</span><span class="p">)</span>
    <span class="n">tyl</span> <span class="o">=</span> <span class="n">TylerEstimator</span><span class="p">(</span><span class="n">normalization</span><span class="o">=</span><span class="s2">&quot;trace&quot;</span><span class="p">,</span> <span class="n">tol</span><span class="o">=</span><span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;tol&quot;</span><span class="p">],</span> <span class="n">iter_max</span><span class="o">=</span><span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;iter_max&quot;</span><span class="p">])</span>
    <span class="n">ph</span> <span class="o">=</span> <span class="mi">0</span> <span class="k">if</span> <span class="n">phase</span> <span class="o">==</span> <span class="s2">&quot;h0&quot;</span> <span class="k">else</span> <span class="mi">1</span>

    <span class="n">out</span> <span class="o">=</span> <span class="p">{</span><span class="n">name</span><span class="p">:</span> <span class="p">[]</span> <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">DETECTORS</span> <span class="k">if</span> <span class="n">_defined</span><span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">P</span><span class="p">)}</span>
    <span class="n">bs</span> <span class="o">=</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;batch&quot;</span><span class="p">]</span>
    <span class="k">for</span> <span class="n">b0</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="mi">0</span><span class="p">,</span> <span class="n">n</span><span class="p">,</span> <span class="n">bs</span><span class="p">):</span>
        <span class="n">nb</span> <span class="o">=</span> <span class="nb">min</span><span class="p">(</span><span class="n">bs</span><span class="p">,</span> <span class="n">n</span> <span class="o">-</span> <span class="n">b0</span><span class="p">)</span>
        <span class="n">Xs</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">generate_fls_clutter</span><span class="p">((</span><span class="n">nb</span><span class="p">,</span> <span class="n">N</span><span class="p">),</span> <span class="n">A</span><span class="p">,</span> <span class="n">B</span><span class="p">,</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;tau_shape&quot;</span><span class="p">],</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;tau_scale&quot;</span><span class="p">],</span>
                                      <span class="n">seed</span><span class="o">=</span><span class="n">_seed</span><span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="n">ph</span><span class="p">,</span> <span class="n">idx</span><span class="p">,</span> <span class="n">b0</span><span class="p">,</span> <span class="mi">0</span><span class="p">))</span>
        <span class="n">z</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">generate_fls_clutter</span><span class="p">((</span><span class="n">nb</span><span class="p">,),</span> <span class="n">A</span><span class="p">,</span> <span class="n">B</span><span class="p">,</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;tau_shape&quot;</span><span class="p">],</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;tau_scale&quot;</span><span class="p">],</span>
                                     <span class="n">seed</span><span class="o">=</span><span class="n">_seed</span><span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="n">ph</span><span class="p">,</span> <span class="n">idx</span><span class="p">,</span> <span class="n">b0</span><span class="p">,</span> <span class="mi">1</span><span class="p">))</span>
        <span class="n">out</span><span class="p">[</span><span class="s2">&quot;NMF-P5&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">fls</span><span class="o">.</span><span class="n">anmf_snr_sweep</span><span class="p">(</span><span class="n">Si_true</span><span class="p">,</span> <span class="n">s</span><span class="p">,</span> <span class="n">z</span><span class="p">,</span> <span class="n">alphas</span><span class="p">))</span>
        <span class="n">Ah</span><span class="p">,</span> <span class="n">Bh</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">kronecker_toeplitz_tyler</span><span class="p">(</span><span class="n">Xs</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">P</span><span class="p">,</span> <span class="n">tol</span><span class="o">=</span><span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;tol&quot;</span><span class="p">],</span>
                                              <span class="n">iter_max</span><span class="o">=</span><span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;iter_max&quot;</span><span class="p">],</span>
                                              <span class="n">inner_iter</span><span class="o">=</span><span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;inner_iter&quot;</span><span class="p">])</span>
        <span class="n">out</span><span class="p">[</span><span class="s2">&quot;ANMF-P5-KT&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">fls</span><span class="o">.</span><span class="n">anmf_snr_sweep</span><span class="p">(</span><span class="n">fls</span><span class="o">.</span><span class="n">kron_inverse</span><span class="p">(</span><span class="n">Ah</span><span class="p">,</span> <span class="n">Bh</span><span class="p">),</span> <span class="n">s</span><span class="p">,</span> <span class="n">z</span><span class="p">,</span> <span class="n">alphas</span><span class="p">))</span>
        <span class="k">if</span> <span class="s2">&quot;ANMF-P5-TYL&quot;</span> <span class="ow">in</span> <span class="n">out</span><span class="p">:</span>
            <span class="n">Si</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">inv</span><span class="p">(</span><span class="n">tyl</span><span class="o">.</span><span class="n">compute</span><span class="p">(</span><span class="n">Xs</span><span class="p">))</span>
            <span class="n">out</span><span class="p">[</span><span class="s2">&quot;ANMF-P5-TYL&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">fls</span><span class="o">.</span><span class="n">anmf_snr_sweep</span><span class="p">(</span><span class="n">Si</span><span class="p">,</span> <span class="n">s</span><span class="p">,</span> <span class="n">z</span><span class="p">,</span> <span class="n">alphas</span><span class="p">))</span>
        <span class="k">if</span> <span class="s2">&quot;ANMF-P1-TYL&quot;</span> <span class="ow">in</span> <span class="n">out</span><span class="p">:</span>
            <span class="n">Si1</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">inv</span><span class="p">(</span><span class="n">tyl</span><span class="o">.</span><span class="n">compute</span><span class="p">(</span><span class="n">Xs</span><span class="p">[</span><span class="o">...</span><span class="p">,</span> <span class="p">:</span><span class="n">m</span><span class="p">]))</span>
            <span class="n">out</span><span class="p">[</span><span class="s2">&quot;ANMF-P1-TYL&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">fls</span><span class="o">.</span><span class="n">anmf_snr_sweep</span><span class="p">(</span><span class="n">Si1</span><span class="p">,</span> <span class="n">s1</span><span class="p">,</span> <span class="n">z</span><span class="p">[:,</span> <span class="p">:</span><span class="n">m</span><span class="p">],</span> <span class="n">alphas</span><span class="p">))</span>
    <span class="k">return</span> <span class="n">N</span><span class="p">,</span> <span class="n">phase</span><span class="p">,</span> <span class="p">{</span><span class="n">k</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">(</span><span class="n">v</span><span class="p">)</span> <span class="k">for</span> <span class="n">k</span><span class="p">,</span> <span class="n">v</span> <span class="ow">in</span> <span class="n">out</span><span class="o">.</span><span class="n">items</span><span class="p">()}</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_tasks</span><span class="p">(</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="n">phase</span><span class="p">,</span> <span class="n">n_trials</span><span class="p">,</span> <span class="n">cfg</span><span class="p">,</span> <span class="n">alphas</span><span class="p">):</span>
    <span class="k">return</span> <span class="p">[(</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="n">phase</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="nb">min</span><span class="p">(</span><span class="n">_TASK_TRIALS</span><span class="p">,</span> <span class="n">n_trials</span> <span class="o">-</span> <span class="n">c</span><span class="p">),</span> <span class="n">cfg</span><span class="p">,</span> <span class="n">alphas</span><span class="p">)</span>
            <span class="k">for</span> <span class="n">i</span><span class="p">,</span> <span class="n">c</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="nb">range</span><span class="p">(</span><span class="mi">0</span><span class="p">,</span> <span class="n">n_trials</span><span class="p">,</span> <span class="n">_TASK_TRIALS</span><span class="p">))]</span>


<span class="c1"># ---------------------------------------------------------------------------</span>
<span class="c1"># Entry point</span>
<span class="c1"># ---------------------------------------------------------------------------</span>

<span class="k">def</span><span class="w"> </span><span class="nf">main</span><span class="p">():</span>
    <span class="n">parser</span> <span class="o">=</span> <span class="n">make_mc_parser</span><span class="p">(</span><span class="vm">__doc__</span><span class="p">)</span>
    <span class="n">add_mc_base_args</span><span class="p">(</span><span class="n">parser</span><span class="p">)</span>
    <span class="n">g</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">add_argument_group</span><span class="p">(</span><span class="s2">&quot;FLS model (JOE26 Sec. V.A)&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--m&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">64</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Sensors per ping (default 64).&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--P&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">5</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Number of pings (default 5).&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--rho-a&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.1</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Ping-to-ping correlation (0.1).&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--rho-b&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.6</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Sensor correlation modulus (0.6).&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--b-phase-sign&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=-</span><span class="mi">1</span><span class="p">,</span> <span class="n">choices</span><span class="o">=</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="o">-</span><span class="mi">1</span><span class="p">),</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Hermitian reading of B (see hdrlib.sonar.fls). Default -1, &quot;</span>
             <span class="s2">&quot;the one that reproduces JOE26.&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--theta&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">28.9</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Target direction, deg (28.9).&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--d-over-lambda&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.55</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Spacing (0.55, SEAPIX).&quot;</span><span class="p">)</span>
    <span class="n">g</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-secondary&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="mi">128</span><span class="p">,</span> <span class="mi">640</span><span class="p">],</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Numbers N of secondary data, one panel each (default 128 640).&quot;</span><span class="p">)</span>
    <span class="n">g2</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">add_argument_group</span><span class="p">(</span><span class="s2">&quot;clutter model&quot;</span><span class="p">)</span>
    <span class="n">g2</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--gaussian&quot;</span><span class="p">,</span> <span class="n">dest</span><span class="o">=</span><span class="s2">&quot;clutter&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="s2">&quot;store_const&quot;</span><span class="p">,</span> <span class="n">const</span><span class="o">=</span><span class="s2">&quot;gaussian&quot;</span><span class="p">,</span>
        <span class="n">default</span><span class="o">=</span><span class="s2">&quot;k&quot;</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Gaussian clutter.&quot;</span><span class="p">)</span>
    <span class="n">g2</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--k-dist&quot;</span><span class="p">,</span> <span class="n">dest</span><span class="o">=</span><span class="s2">&quot;clutter&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="s2">&quot;store_const&quot;</span><span class="p">,</span> <span class="n">const</span><span class="o">=</span><span class="s2">&quot;k&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;K-distributed clutter (default, as in JOE26).&quot;</span><span class="p">)</span>
    <span class="n">g2</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--nu&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.5</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;K shape parameter (0.5).&quot;</span><span class="p">)</span>
    <span class="n">g3</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">add_argument_group</span><span class="p">(</span><span class="s2">&quot;SNR sweep and Monte Carlo&quot;</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--snr-min&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=-</span><span class="mf">40.0</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--snr-max&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.0</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-snr&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">41</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--pfa&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">1e-2</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-trials-h0&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">10000</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-trials-h1&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">2000</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--batch&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">1</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Trials stacked per estimate call (default 1: a batch waits for its slowest trial).&quot;</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--tol&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">1e-4</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Estimator tolerance (default 1e-4: the estimate is then within 1e-3 of the</span><span class="se">\n</span><span class="s2">&quot;</span>
             <span class="s2">&quot;converged one, 20x below its error to the truth; the H0 quantile moves by 2e-4).&quot;</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--iter-max&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">100</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Estimator iterations.&quot;</span><span class="p">)</span>
    <span class="n">g3</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--inner-iter&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">5</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;KT inner steps per block.&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--debug&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="s2">&quot;store_true&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Pipeline check in a minute: fewer trials and SNR points, NOT a result.&quot;</span><span class="p">)</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>
    <span class="n">logging</span><span class="o">.</span><span class="n">basicConfig</span><span class="p">(</span><span class="n">level</span><span class="o">=</span><span class="n">logging</span><span class="o">.</span><span class="n">INFO</span><span class="p">,</span> <span class="nb">format</span><span class="o">=</span><span class="s2">&quot;</span><span class="si">%(levelname)s</span><span class="s2"> </span><span class="si">%(message)s</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">debug</span><span class="p">:</span>
        <span class="n">smc</span><span class="o">.</span><span class="n">apply_debug</span><span class="p">(</span><span class="n">args</span><span class="p">,</span> <span class="n">logger</span><span class="p">,</span> <span class="n">n_trials_h0</span><span class="o">=</span><span class="mi">400</span><span class="p">,</span> <span class="n">n_trials_h1</span><span class="o">=</span><span class="mi">200</span><span class="p">,</span> <span class="n">n_snr</span><span class="o">=</span><span class="mi">11</span><span class="p">)</span>
    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">backend</span> <span class="o">!=</span> <span class="s2">&quot;numpy&quot;</span><span class="p">:</span>
        <span class="n">parser</span><span class="o">.</span><span class="n">error</span><span class="p">(</span><span class="s2">&quot;mc_fls_pd_snr runs on the numpy backend only (Pool over trials).&quot;</span><span class="p">)</span>

    <span class="n">m</span><span class="p">,</span> <span class="n">P</span> <span class="o">=</span> <span class="n">args</span><span class="o">.</span><span class="n">m</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">P</span>
    <span class="n">tau_shape</span><span class="p">,</span> <span class="n">tau_scale</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">clutter_params</span><span class="p">(</span><span class="n">args</span><span class="p">)</span>
    <span class="n">cfg</span> <span class="o">=</span> <span class="nb">dict</span><span class="p">(</span><span class="n">m</span><span class="o">=</span><span class="n">m</span><span class="p">,</span> <span class="n">P</span><span class="o">=</span><span class="n">P</span><span class="p">,</span> <span class="n">rho_a</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">rho_a</span><span class="p">,</span> <span class="n">rho_b</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">rho_b</span><span class="p">,</span> <span class="n">b_phase_sign</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">b_phase_sign</span><span class="p">,</span>
               <span class="n">theta</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">theta</span><span class="p">,</span> <span class="n">d_over_lambda</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">d_over_lambda</span><span class="p">,</span> <span class="n">tau_shape</span><span class="o">=</span><span class="n">tau_shape</span><span class="p">,</span>
               <span class="n">tau_scale</span><span class="o">=</span><span class="n">tau_scale</span><span class="p">,</span> <span class="n">tol</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">tol</span><span class="p">,</span> <span class="n">iter_max</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">iter_max</span><span class="p">,</span>
               <span class="n">inner_iter</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">inner_iter</span><span class="p">,</span> <span class="n">batch</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">batch</span><span class="p">)</span>
    <span class="n">A</span><span class="p">,</span> <span class="n">B</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">make_fls_covariance</span><span class="p">(</span><span class="n">m</span><span class="p">,</span> <span class="n">P</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">rho_a</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">rho_b</span><span class="p">,</span> <span class="n">b_phase_sign</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">b_phase_sign</span><span class="p">)</span>
    <span class="n">snr_db</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linspace</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">snr_min</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">snr_max</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_snr</span><span class="p">)</span>
    <span class="n">alphas</span> <span class="o">=</span> <span class="n">fls</span><span class="o">.</span><span class="n">snr_to_alpha</span><span class="p">(</span><span class="n">snr_db</span><span class="p">,</span> <span class="n">A</span><span class="p">,</span> <span class="n">B</span><span class="p">)</span>
    <span class="n">Ns</span> <span class="o">=</span> <span class="nb">sorted</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">n_secondary</span><span class="p">)</span>
    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;FLS PD-vs-SNR: m=</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">, P=</span><span class="si">{</span><span class="n">P</span><span class="si">}</span><span class="s2">, N=</span><span class="si">{</span><span class="n">Ns</span><span class="si">}</span><span class="s2">, clutter=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">clutter</span><span class="si">}</span><span class="s2"> (nu=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">nu</span><span class="si">}</span><span class="s2">), &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;pfa=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">pfa</span><span class="si">}</span><span class="s2">, n_h0=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials_h0</span><span class="si">}</span><span class="s2">, n_h1=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials_h1</span><span class="si">}</span><span class="s2">, &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;n_snr=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_snr</span><span class="si">}</span><span class="s2">, B sign=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">b_phase_sign</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="n">tasks</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="k">for</span> <span class="n">N</span> <span class="ow">in</span> <span class="n">Ns</span><span class="p">:</span>
        <span class="n">tasks</span> <span class="o">+=</span> <span class="n">_tasks</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="s2">&quot;h0&quot;</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_trials_h0</span><span class="p">,</span> <span class="n">cfg</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">zeros</span><span class="p">(</span><span class="mi">1</span><span class="p">))</span>
        <span class="n">tasks</span> <span class="o">+=</span> <span class="n">_tasks</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">,</span> <span class="n">N</span><span class="p">,</span> <span class="s2">&quot;h1&quot;</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_trials_h1</span><span class="p">,</span> <span class="n">cfg</span><span class="p">,</span> <span class="n">alphas</span><span class="p">)</span>
    <span class="c1"># Large N first: the longest tasks start early, the pool drains evenly.</span>
    <span class="n">tasks</span><span class="o">.</span><span class="n">sort</span><span class="p">(</span><span class="n">key</span><span class="o">=</span><span class="k">lambda</span> <span class="n">t</span><span class="p">:</span> <span class="o">-</span><span class="n">t</span><span class="p">[</span><span class="mi">1</span><span class="p">])</span>
    <span class="n">total</span> <span class="o">=</span> <span class="nb">sum</span><span class="p">(</span><span class="n">t</span><span class="p">[</span><span class="mi">4</span><span class="p">]</span> <span class="k">for</span> <span class="n">t</span> <span class="ow">in</span> <span class="n">tasks</span><span class="p">)</span>

    <span class="n">acc</span><span class="p">:</span> <span class="nb">dict</span> <span class="o">=</span> <span class="p">{(</span><span class="n">N</span><span class="p">,</span> <span class="n">ph</span><span class="p">):</span> <span class="p">{}</span> <span class="k">for</span> <span class="n">N</span> <span class="ow">in</span> <span class="n">Ns</span> <span class="k">for</span> <span class="n">ph</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;h0&quot;</span><span class="p">,</span> <span class="s2">&quot;h1&quot;</span><span class="p">)}</span>
    <span class="n">t0</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">perf_counter</span><span class="p">()</span>
    <span class="k">with</span> <span class="n">Progress</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">export_path</span><span class="p">,</span> <span class="n">total</span><span class="p">,</span> <span class="n">description</span><span class="o">=</span><span class="s2">&quot;FLS trials&quot;</span><span class="p">,</span> <span class="n">unit</span><span class="o">=</span><span class="s2">&quot;trials&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">progress</span><span class="p">:</span>
        <span class="k">with</span> <span class="n">Pool</span><span class="p">(</span><span class="n">processes</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">n_workers</span><span class="p">)</span> <span class="k">as</span> <span class="n">pool</span><span class="p">:</span>
            <span class="k">for</span> <span class="n">N</span><span class="p">,</span> <span class="n">phase</span><span class="p">,</span> <span class="n">stats</span> <span class="ow">in</span> <span class="n">pool</span><span class="o">.</span><span class="n">imap_unordered</span><span class="p">(</span><span class="n">_worker</span><span class="p">,</span> <span class="n">tasks</span><span class="p">):</span>
                <span class="k">for</span> <span class="n">k</span><span class="p">,</span> <span class="n">v</span> <span class="ow">in</span> <span class="n">stats</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
                    <span class="n">acc</span><span class="p">[(</span><span class="n">N</span><span class="p">,</span> <span class="n">phase</span><span class="p">)]</span><span class="o">.</span><span class="n">setdefault</span><span class="p">(</span><span class="n">k</span><span class="p">,</span> <span class="p">[])</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">v</span><span class="p">)</span>
                <span class="n">progress</span><span class="o">.</span><span class="n">step</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="nb">next</span><span class="p">(</span><span class="nb">iter</span><span class="p">(</span><span class="n">stats</span><span class="o">.</span><span class="n">values</span><span class="p">()))))</span>
    <span class="n">elapsed</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">perf_counter</span><span class="p">()</span> <span class="o">-</span> <span class="n">t0</span>
    <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;Done in </span><span class="si">{</span><span class="n">elapsed</span><span class="si">:</span><span class="s2">.1f</span><span class="si">}</span><span class="s2">s&quot;</span><span class="p">)</span>

    <span class="n">export</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;snr_db&quot;</span><span class="p">:</span> <span class="n">snr_db</span><span class="p">,</span> <span class="s2">&quot;n_secondary&quot;</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">Ns</span><span class="p">),</span>
              <span class="s2">&quot;detector_names&quot;</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">DETECTORS</span><span class="p">),</span> <span class="s2">&quot;pfa&quot;</span><span class="p">:</span> <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">pfa</span><span class="p">)}</span>
    <span class="k">for</span> <span class="n">N</span> <span class="ow">in</span> <span class="n">Ns</span><span class="p">:</span>
        <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">DETECTORS</span><span class="p">:</span>
            <span class="n">key</span> <span class="o">=</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">_N</span><span class="si">{</span><span class="n">N</span><span class="si">}</span><span class="s2">&quot;</span>
            <span class="k">if</span> <span class="n">name</span> <span class="ow">not</span> <span class="ow">in</span> <span class="n">acc</span><span class="p">[(</span><span class="n">N</span><span class="p">,</span> <span class="s2">&quot;h0&quot;</span><span class="p">)]:</span>
                <span class="n">export</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;pd_</span><span class="si">{</span><span class="n">key</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">full</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">n_snr</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">nan</span><span class="p">)</span>
                <span class="k">continue</span>
            <span class="n">h0</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">(</span><span class="n">acc</span><span class="p">[(</span><span class="n">N</span><span class="p">,</span> <span class="s2">&quot;h0&quot;</span><span class="p">)][</span><span class="n">name</span><span class="p">])[:,</span> <span class="mi">0</span><span class="p">]</span>
            <span class="n">h1</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">(</span><span class="n">acc</span><span class="p">[(</span><span class="n">N</span><span class="p">,</span> <span class="s2">&quot;h1&quot;</span><span class="p">)][</span><span class="n">name</span><span class="p">])</span>
            <span class="n">thr</span> <span class="o">=</span> <span class="n">smc</span><span class="o">.</span><span class="n">threshold_at_pfa</span><span class="p">(</span><span class="n">h0</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">pfa</span><span class="p">)</span>
            <span class="n">export</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;h0_</span><span class="si">{</span><span class="n">key</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">h0</span>
            <span class="n">export</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;thr_</span><span class="si">{</span><span class="n">key</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">thr</span><span class="p">)</span>
            <span class="n">export</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;pd_</span><span class="si">{</span><span class="n">key</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">h1</span> <span class="o">&gt;</span> <span class="n">thr</span><span class="p">,</span> <span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">)</span>
            <span class="n">i</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">searchsorted</span><span class="p">(</span><span class="n">export</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;pd_</span><span class="si">{</span><span class="n">key</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">],</span> <span class="mf">0.8</span><span class="p">)</span>
            <span class="n">logger</span><span class="o">.</span><span class="n">info</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;N=</span><span class="si">{</span><span class="n">N</span><span class="si">:</span><span class="s2">4d</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">name</span><span class="si">:</span><span class="s2">12s</span><span class="si">}</span><span class="s2"> PD(max)=</span><span class="si">{</span><span class="n">export</span><span class="p">[</span><span class="sa">f</span><span class="s1">&#39;pd_</span><span class="si">{</span><span class="n">key</span><span class="si">}</span><span class="s1">&#39;</span><span class="p">]</span><span class="o">.</span><span class="n">max</span><span class="p">()</span><span class="si">:</span><span class="s2">.3f</span><span class="si">}</span><span class="s2">&quot;</span>
                        <span class="o">+</span> <span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  SNR@0.8≈</span><span class="si">{</span><span class="n">snr_db</span><span class="p">[</span><span class="n">i</span><span class="p">]</span><span class="si">:</span><span class="s2">.1f</span><span class="si">}</span><span class="s2"> dB&quot;</span> <span class="k">if</span> <span class="n">i</span> <span class="o">&lt;</span> <span class="n">args</span><span class="o">.</span><span class="n">n_snr</span> <span class="k">else</span> <span class="s2">&quot;&quot;</span><span class="p">))</span>

    <span class="n">clutter_tag</span> <span class="o">=</span> <span class="n">args</span><span class="o">.</span><span class="n">clutter</span> <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">clutter</span> <span class="o">==</span> <span class="s2">&quot;gaussian&quot;</span> <span class="k">else</span> <span class="sa">f</span><span class="s2">&quot;k_nu</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">nu</span><span class="si">}</span><span class="s2">&quot;</span>
    <span class="n">stem_tag</span> <span class="o">=</span> <span class="sa">f</span><span class="s2">&quot;m</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">_P</span><span class="si">{</span><span class="n">P</span><span class="si">}</span><span class="s2">_</span><span class="si">{</span><span class="n">clutter_tag</span><span class="si">}</span><span class="s2">_pfa</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">pfa</span><span class="si">:</span><span class="s2">g</span><span class="si">}</span><span class="s2">_n</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_trials_h1</span><span class="si">}</span><span class="s2">&quot;</span>
    <span class="n">exporter</span> <span class="o">=</span> <span class="n">MCResultExporter</span><span class="p">(</span><span class="n">args</span><span class="p">,</span> <span class="n">Path</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">export_path</span><span class="p">),</span> <span class="n">stem_tag</span><span class="p">,</span>
                                <span class="n">plot_template</span><span class="o">=</span><span class="n">smc</span><span class="o">.</span><span class="n">_MC_FLS_PD_SNR_TEMPLATE</span><span class="p">)</span>
    <span class="n">title</span> <span class="o">=</span> <span class="sa">f</span><span class="s2">&quot;PD vs SNR — FLS multi-pings (m=</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">, P=</span><span class="si">{</span><span class="n">P</span><span class="si">}</span><span class="s2">, </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">clutter</span><span class="si">}</span><span class="s2">, PFA=</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">pfa</span><span class="si">:</span><span class="s2">g</span><span class="si">}</span><span class="s2">)&quot;</span>
    <span class="n">exporter</span><span class="o">.</span><span class="n">save</span><span class="p">(</span><span class="n">export</span><span class="p">,</span> <span class="s2">&quot;sonar_fls_pd_snr&quot;</span><span class="p">,</span> <span class="n">elapsed</span><span class="p">,</span> <span class="n">title</span><span class="p">)</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">main</span><span class="p">()</span>
</pre></div>

</div>
</details>

## Parameters

<div class="params">
<div class="param">
<div class="param-head">
<span class="param-flag">--m</span><span class="param-type">int</span><span class="param-default">default <b>64</b></span>
</div>
<p class="param-help">Sensors per ping (default 64).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--P</span><span class="param-type">int</span><span class="param-default">default <b>5</b></span>
</div>
<p class="param-help">Number of pings (default 5).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--rho-a</span><span class="param-type">float</span><span class="param-default">default <b>0.1</b></span>
</div>
<p class="param-help">Ping-to-ping correlation (0.1).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--rho-b</span><span class="param-type">float</span><span class="param-default">default <b>0.6</b></span>
</div>
<p class="param-help">Sensor correlation modulus (0.6).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--b-phase-sign</span><span class="param-type">int</span><span class="param-default">default <b>-1</b></span>
</div>
<p class="param-help">Hermitian reading of B (see hdrlib.sonar.fls). Default -1, the one that reproduces JOE26.</p><p class="param-choices">choices: 1, -1</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--theta</span><span class="param-type">float</span><span class="param-default">default <b>28.9</b></span>
</div>
<p class="param-help">Target direction, deg (28.9).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--d-over-lambda</span><span class="param-type">float</span><span class="param-default">default <b>0.55</b></span>
</div>
<p class="param-help">Spacing (0.55, SEAPIX).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-secondary</span><span class="param-type">int</span><span class="param-default">default <b>[128, 640]</b></span>
</div>
<p class="param-help">Numbers N of secondary data, one panel each (default 128 640).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--gaussian</span><span class="param-default">default <b>k</b></span>
</div>
<p class="param-help">Gaussian clutter.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--k-dist</span>
</div>
<p class="param-help">K-distributed clutter (default, as in JOE26).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--nu</span><span class="param-type">float</span><span class="param-default">default <b>0.5</b></span>
</div>
<p class="param-help">K shape parameter (0.5).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--snr-min</span><span class="param-type">float</span><span class="param-default">default <b>-40.0</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--snr-max</span><span class="param-type">float</span><span class="param-default">default <b>0.0</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-snr</span><span class="param-type">int</span><span class="param-default">default <b>41</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--pfa</span><span class="param-type">float</span><span class="param-default">default <b>0.01</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-trials-h0</span><span class="param-type">int</span><span class="param-default">default <b>10000</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-trials-h1</span><span class="param-type">int</span><span class="param-default">default <b>2000</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--batch</span><span class="param-type">int</span><span class="param-default">default <b>1</b></span>
</div>
<p class="param-help">Trials stacked per estimate call (default 1: a batch waits for its slowest trial).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--tol</span><span class="param-type">float</span><span class="param-default">default <b>0.0001</b></span>
</div>
<p class="param-help">Estimator tolerance (default 1e-4: the estimate is then within 1e-3 of the
converged one, 20x below its error to the truth; the H0 quantile moves by 2e-4).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--iter-max</span><span class="param-type">int</span><span class="param-default">default <b>100</b></span>
</div>
<p class="param-help">Estimator iterations.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--inner-iter</span><span class="param-type">int</span><span class="param-default">default <b>5</b></span>
</div>
<p class="param-help">KT inner steps per block.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--debug</span><span class="param-type">flag</span>
</div>
<p class="param-help">Pipeline check in a minute: fewer trials and SNR points, NOT a result.</p>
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
<div class="plotly-wrap" data-src="../../assets/data/sonar_fls_pd_snr.json" data-title="sonar_fls_pd_snr"></div>
<details class="exp-params" open>
<summary>parameters · fls-pd-rsb</summary>
<div class="exp-log-text">--n-trials 10000
--seed 42
--backend numpy
--m 64
--P 5
--rho-a 0.1
--rho-b 0.6
--b-phase-sign -1
--theta 28.9
--d-over-lambda 0.55
--n-secondary 128 640
--k-dist k
--nu 0.5
--snr-min -40.0
--snr-max 0.0
--n-snr 41
--pfa 0.01
--n-trials-h0 10000
--n-trials-h1 2000
--batch 1
--tol 0.0001
--iter-max 100
--inner-iter 5

commit 8727b4a + uncommitted changes · 2026-12-09</div>
</details>
</div>

## Config

`2-detection/experiments/sonar/sonar_fls_pd_snr.yaml`

<a class="back-link" href="../../chapters/2-detection/">← All experiments in 2 · Detection</a>
