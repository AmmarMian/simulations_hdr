<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/4-deeplearning/">4 · Deep Learning</a>
<span class="sep">/</span>
<span class="here">spdnet_batchnorm_cost</span>
</nav>

# spdnet_batchnorm_cost

Time and retained autograd memory of the SPD batch-norm layer, hand-written backward against automatic differentiation

**Tags:** `deeplearning`  `spdnet`  `batchnorm`  `cost`

## Run

```sh
uv run python 4-deeplearning/batchnorm_cost/main.py
```

<span class="marginnote">
  <span class="mn-label">Run · cout-bn</span>
  <code>4 commands, listed below</code><br>
  <span class="mn-date">959b9b7 · 2026-12-14</span>
</span>


<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/4-deeplearning/batchnorm_cost/main.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">374 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">4-deeplearning/batchnorm_cost/main.py</p>
<div class="highlight"><pre><span></span><span class="c1"># What the hand-written backward of the batch-norm layer costs, and what it saves.</span>
<span class="c1">#</span>
<span class="c1"># Volet 1 of sec:spdnet-batchnorm-resultats. The figures of the article that</span>
<span class="c1"># section reports were produced by code that was never committed — none of the</span>
<span class="c1"># five SPDnet repositories contains any timing or memory instrumentation — so</span>
<span class="c1"># this is a rewrite rather than a replay. It needs no data.</span>
<span class="c1">#</span>
<span class="c1"># On memory. The article measures torch.cuda.max_memory_allocated, which needs</span>
<span class="c1"># a GPU and mixes the quantity of interest with the allocator&#39;s behaviour. What</span>
<span class="c1"># prop:spdnet-grad-geo actually predicts is narrower and exactly measurable:</span>
<span class="c1"># automatic differentiation has to *retain the n_iterations iterates* of the</span>
<span class="c1"># fixed point eq:spdnet-geometrique-iteration, where the hand-written backward</span>
<span class="c1"># recomputes what it needs. torch.autograd.graph.saved_tensors_hooks intercepts</span>
<span class="c1"># every tensor the graph keeps alive, so summing their sizes measures precisely</span>
<span class="c1"># that, on any device. Peak allocator memory is reported too when running on</span>
<span class="c1"># CUDA, so the two can be compared against the article.</span>
<span class="c1">#</span>
<span class="c1"># On time. Measured, and reported without being oversold: on CPU the manual</span>
<span class="c1"># backward of the geometric mean is *slower* than autograd. The case for</span>
<span class="c1"># deriving by hand is memory and numerical robustness, not speed, and the</span>
<span class="c1"># chapter should say so plainly.</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">argparse</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">os</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">time</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">matplotlib.pyplot</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">plt</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">torch</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.exporter</span><span class="w"> </span><span class="kn">import</span> <span class="n">save_tikz</span><span class="p">,</span> <span class="n">write_prov_sidecar</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.mc</span><span class="w"> </span><span class="kn">import</span> <span class="n">Progress</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.plot_style</span><span class="w"> </span><span class="kn">import</span> <span class="n">apply_style</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">yetanotherspdnet.nn.batchnorm</span><span class="w"> </span><span class="kn">import</span> <span class="n">BatchNormSPDMean</span><span class="p">,</span> <span class="n">BatchNormSPDMeanScalarVariance</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">yetanotherspdnet.random.spd</span><span class="w"> </span><span class="kn">import</span> <span class="n">random_SPD</span>

<span class="c1"># The two means the article compares: the one with no closed form, whose</span>
<span class="c1"># backward has to unroll a fixed point, and the closed-form alternative that</span>
<span class="c1"># replaces it.</span>
<span class="n">MEANS</span> <span class="o">=</span> <span class="p">{</span>
    <span class="s2">&quot;affine_invariant&quot;</span><span class="p">:</span> <span class="s2">&quot;géométrique&quot;</span><span class="p">,</span>
    <span class="s2">&quot;geometric_arithmetic_harmonic&quot;</span><span class="p">:</span> <span class="sa">r</span><span class="s2">&quot;\textsc</span><span class="si">{gah}</span><span class="s2">&quot;</span><span class="p">,</span>
    <span class="c1"># The other closed-form means of the chapter, and GBWBN (Bures-Wasserstein,</span>
    <span class="c1"># iterative, through the scalar-dispersion layer of yetanotherspdnet main).</span>
    <span class="s2">&quot;arithmetic&quot;</span><span class="p">:</span> <span class="s2">&quot;arithmétique&quot;</span><span class="p">,</span>
    <span class="s2">&quot;harmonic&quot;</span><span class="p">:</span> <span class="s2">&quot;harmonique&quot;</span><span class="p">,</span>
    <span class="s2">&quot;log_euclidean&quot;</span><span class="p">:</span> <span class="s2">&quot;log-euclidienne&quot;</span><span class="p">,</span>
    <span class="s2">&quot;bures_wasserstein&quot;</span><span class="p">:</span> <span class="sa">r</span><span class="s2">&quot;\textsc</span><span class="si">{gbwbn}</span><span class="s2">&quot;</span><span class="p">,</span>
<span class="p">}</span>
<span class="n">ITERATIVE</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;affine_invariant&quot;</span><span class="p">,</span> <span class="s2">&quot;bures_wasserstein&quot;</span><span class="p">}</span>


<span class="k">class</span><span class="w"> </span><span class="nc">GraphFootprint</span><span class="p">:</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Bytes retained by the autograd graph inside the ``with`` block.</span>

<span class="sd">    Counts every tensor saved for backward, once per storage: a tensor saved by</span>
<span class="sd">    several nodes is one allocation, and counting it twice would inflate the</span>
<span class="sd">    manual path and the automatic one differently.</span>
<span class="sd">    &quot;&quot;&quot;</span>

    <span class="k">def</span><span class="w"> </span><span class="fm">__init__</span><span class="p">(</span><span class="bp">self</span><span class="p">):</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">total</span> <span class="o">=</span> <span class="mi">0</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">_seen</span> <span class="o">=</span> <span class="nb">set</span><span class="p">()</span>

    <span class="k">def</span><span class="w"> </span><span class="fm">__enter__</span><span class="p">(</span><span class="bp">self</span><span class="p">):</span>
        <span class="k">def</span><span class="w"> </span><span class="nf">pack</span><span class="p">(</span><span class="n">tensor</span><span class="p">):</span>
            <span class="n">key</span> <span class="o">=</span> <span class="n">tensor</span><span class="o">.</span><span class="n">untyped_storage</span><span class="p">()</span><span class="o">.</span><span class="n">data_ptr</span><span class="p">()</span>
            <span class="k">if</span> <span class="n">key</span> <span class="ow">not</span> <span class="ow">in</span> <span class="bp">self</span><span class="o">.</span><span class="n">_seen</span><span class="p">:</span>
                <span class="bp">self</span><span class="o">.</span><span class="n">_seen</span><span class="o">.</span><span class="n">add</span><span class="p">(</span><span class="n">key</span><span class="p">)</span>
                <span class="bp">self</span><span class="o">.</span><span class="n">total</span> <span class="o">+=</span> <span class="n">tensor</span><span class="o">.</span><span class="n">untyped_storage</span><span class="p">()</span><span class="o">.</span><span class="n">nbytes</span><span class="p">()</span>
            <span class="k">return</span> <span class="n">tensor</span>

        <span class="bp">self</span><span class="o">.</span><span class="n">_hooks</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">autograd</span><span class="o">.</span><span class="n">graph</span><span class="o">.</span><span class="n">saved_tensors_hooks</span><span class="p">(</span><span class="n">pack</span><span class="p">,</span> <span class="k">lambda</span> <span class="n">t</span><span class="p">:</span> <span class="n">t</span><span class="p">)</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">_hooks</span><span class="o">.</span><span class="fm">__enter__</span><span class="p">()</span>
        <span class="k">return</span> <span class="bp">self</span>

    <span class="k">def</span><span class="w"> </span><span class="fm">__exit__</span><span class="p">(</span><span class="bp">self</span><span class="p">,</span> <span class="o">*</span><span class="n">exc</span><span class="p">):</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">_hooks</span><span class="o">.</span><span class="fm">__exit__</span><span class="p">(</span><span class="o">*</span><span class="n">exc</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">build</span><span class="p">(</span><span class="n">n_features</span><span class="p">,</span> <span class="n">mean_type</span><span class="p">,</span> <span class="n">use_autograd</span><span class="p">,</span> <span class="n">depth</span><span class="p">,</span> <span class="n">n_iterations</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;A stack of ``depth`` batch-norm layers, which is what the depth sweep varies.&quot;&quot;&quot;</span>
    <span class="n">options</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;n_iterations&quot;</span><span class="p">:</span> <span class="n">n_iterations</span><span class="p">}</span> <span class="k">if</span> <span class="n">mean_type</span> <span class="ow">in</span> <span class="n">ITERATIVE</span> <span class="k">else</span> <span class="kc">None</span>
    <span class="n">layer</span> <span class="o">=</span> <span class="n">BatchNormSPDMeanScalarVariance</span> <span class="k">if</span> <span class="n">mean_type</span> <span class="o">==</span> <span class="s2">&quot;bures_wasserstein&quot;</span> <span class="k">else</span> <span class="n">BatchNormSPDMean</span>
    <span class="k">return</span> <span class="n">torch</span><span class="o">.</span><span class="n">nn</span><span class="o">.</span><span class="n">Sequential</span><span class="p">(</span>
        <span class="o">*</span><span class="p">[</span>
            <span class="n">layer</span><span class="p">(</span>
                <span class="n">n_features</span><span class="p">,</span>
                <span class="n">mean_type</span><span class="o">=</span><span class="n">mean_type</span><span class="p">,</span>
                <span class="n">mean_options</span><span class="o">=</span><span class="n">options</span><span class="p">,</span>
                <span class="n">use_autograd</span><span class="o">=</span><span class="n">use_autograd</span><span class="p">,</span>
                <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span>
                <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">,</span>
            <span class="p">)</span>
            <span class="k">for</span> <span class="n">_</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">depth</span><span class="p">)</span>
        <span class="p">]</span>
    <span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">one_measurement</span><span class="p">(</span>
    <span class="n">n_features</span><span class="p">,</span> <span class="n">batch_size</span><span class="p">,</span> <span class="n">depth</span><span class="p">,</span> <span class="n">mean_type</span><span class="p">,</span> <span class="n">use_autograd</span><span class="p">,</span> <span class="n">args</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span>
<span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Time and retained memory of one forward and backward pass.&quot;&quot;&quot;</span>
    <span class="n">generator</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">Generator</span><span class="p">(</span><span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">)</span>
    <span class="n">generator</span><span class="o">.</span><span class="n">manual_seed</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">data</span> <span class="o">=</span> <span class="n">random_SPD</span><span class="p">(</span>
        <span class="n">n_features</span><span class="p">,</span> <span class="n">batch_size</span><span class="p">,</span> <span class="n">cond</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">cond</span><span class="p">,</span>
        <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">,</span> <span class="n">generator</span><span class="o">=</span><span class="n">generator</span><span class="p">,</span>
    <span class="p">)</span><span class="o">.</span><span class="n">clone</span><span class="p">()</span><span class="o">.</span><span class="n">requires_grad_</span><span class="p">(</span><span class="kc">True</span><span class="p">)</span>

    <span class="n">model</span> <span class="o">=</span> <span class="n">build</span><span class="p">(</span>
        <span class="n">n_features</span><span class="p">,</span> <span class="n">mean_type</span><span class="p">,</span> <span class="n">use_autograd</span><span class="p">,</span> <span class="n">depth</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">n_iterations</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span>
    <span class="p">)</span>

    <span class="c1"># One untimed pass first: the first call through a spectral layer pays for</span>
    <span class="c1"># lazily initialised buffers and, on CUDA, for the kernels themselves.</span>
    <span class="p">(</span><span class="n">model</span><span class="p">(</span><span class="n">data</span><span class="p">)</span> <span class="o">**</span> <span class="mi">2</span><span class="p">)</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span><span class="o">.</span><span class="n">backward</span><span class="p">()</span>
    <span class="n">data</span><span class="o">.</span><span class="n">grad</span> <span class="o">=</span> <span class="kc">None</span>

    <span class="k">if</span> <span class="n">device</span><span class="o">.</span><span class="n">type</span> <span class="o">==</span> <span class="s2">&quot;cuda&quot;</span><span class="p">:</span>
        <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">synchronize</span><span class="p">()</span>
        <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">reset_peak_memory_stats</span><span class="p">()</span>

    <span class="n">footprint</span> <span class="o">=</span> <span class="n">GraphFootprint</span><span class="p">()</span>
    <span class="n">start</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">perf_counter</span><span class="p">()</span>
    <span class="k">for</span> <span class="n">_</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">n_repeats</span><span class="p">):</span>
        <span class="n">data</span><span class="o">.</span><span class="n">grad</span> <span class="o">=</span> <span class="kc">None</span>
        <span class="k">with</span> <span class="n">footprint</span><span class="p">:</span>
            <span class="n">loss</span> <span class="o">=</span> <span class="p">(</span><span class="n">model</span><span class="p">(</span><span class="n">data</span><span class="p">)</span> <span class="o">**</span> <span class="mi">2</span><span class="p">)</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span>
        <span class="n">loss</span><span class="o">.</span><span class="n">backward</span><span class="p">()</span>
    <span class="k">if</span> <span class="n">device</span><span class="o">.</span><span class="n">type</span> <span class="o">==</span> <span class="s2">&quot;cuda&quot;</span><span class="p">:</span>
        <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">synchronize</span><span class="p">()</span>
    <span class="n">elapsed</span> <span class="o">=</span> <span class="p">(</span><span class="n">time</span><span class="o">.</span><span class="n">perf_counter</span><span class="p">()</span> <span class="o">-</span> <span class="n">start</span><span class="p">)</span> <span class="o">/</span> <span class="n">args</span><span class="o">.</span><span class="n">n_repeats</span>

    <span class="k">return</span> <span class="p">{</span>
        <span class="s2">&quot;time&quot;</span><span class="p">:</span> <span class="n">elapsed</span><span class="p">,</span>
        <span class="c1"># The hooks fire on every repeat, so divide back out.</span>
        <span class="s2">&quot;graph_bytes&quot;</span><span class="p">:</span> <span class="n">footprint</span><span class="o">.</span><span class="n">total</span> <span class="o">/</span> <span class="n">args</span><span class="o">.</span><span class="n">n_repeats</span><span class="p">,</span>
        <span class="s2">&quot;peak_bytes&quot;</span><span class="p">:</span> <span class="p">(</span>
            <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">max_memory_allocated</span><span class="p">()</span> <span class="k">if</span> <span class="n">device</span><span class="o">.</span><span class="n">type</span> <span class="o">==</span> <span class="s2">&quot;cuda&quot;</span> <span class="k">else</span> <span class="nb">float</span><span class="p">(</span><span class="s2">&quot;nan&quot;</span><span class="p">)</span>
        <span class="p">),</span>
    <span class="p">}</span>


<span class="n">SWEEPS</span> <span class="o">=</span> <span class="p">{</span>
    <span class="s2">&quot;size&quot;</span><span class="p">:</span> <span class="p">(</span><span class="s2">&quot;taille de matrice&quot;</span><span class="p">,</span> <span class="k">lambda</span> <span class="n">v</span><span class="p">,</span> <span class="n">a</span><span class="p">:</span> <span class="nb">dict</span><span class="p">(</span><span class="n">n_features</span><span class="o">=</span><span class="n">v</span><span class="p">,</span> <span class="n">batch_size</span><span class="o">=</span><span class="n">a</span><span class="o">.</span><span class="n">batch_size</span><span class="p">,</span> <span class="n">depth</span><span class="o">=</span><span class="mi">1</span><span class="p">)),</span>
    <span class="s2">&quot;batch&quot;</span><span class="p">:</span> <span class="p">(</span><span class="s2">&quot;taille de batch&quot;</span><span class="p">,</span> <span class="k">lambda</span> <span class="n">v</span><span class="p">,</span> <span class="n">a</span><span class="p">:</span> <span class="nb">dict</span><span class="p">(</span><span class="n">n_features</span><span class="o">=</span><span class="n">a</span><span class="o">.</span><span class="n">n_features</span><span class="p">,</span> <span class="n">batch_size</span><span class="o">=</span><span class="n">v</span><span class="p">,</span> <span class="n">depth</span><span class="o">=</span><span class="mi">1</span><span class="p">)),</span>
    <span class="s2">&quot;depth&quot;</span><span class="p">:</span> <span class="p">(</span><span class="s2">&quot;profondeur&quot;</span><span class="p">,</span> <span class="k">lambda</span> <span class="n">v</span><span class="p">,</span> <span class="n">a</span><span class="p">:</span> <span class="nb">dict</span><span class="p">(</span><span class="n">n_features</span><span class="o">=</span><span class="n">a</span><span class="o">.</span><span class="n">n_features</span><span class="p">,</span> <span class="n">batch_size</span><span class="o">=</span><span class="n">a</span><span class="o">.</span><span class="n">batch_size</span><span class="p">,</span> <span class="n">depth</span><span class="o">=</span><span class="n">v</span><span class="p">)),</span>
    <span class="s2">&quot;iterations&quot;</span><span class="p">:</span> <span class="p">(</span><span class="s2">&quot;itérations du point fixe&quot;</span><span class="p">,</span> <span class="kc">None</span><span class="p">),</span>
<span class="p">}</span>


<span class="k">def</span><span class="w"> </span><span class="nf">run_sweep</span><span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">values</span><span class="p">,</span> <span class="n">args</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Every (mean, differentiation) combination along one axis.&quot;&quot;&quot;</span>
    <span class="n">records</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="c1"># One step per point of the swept axis: the cost grows steeply along it,</span>
    <span class="c1"># so a finer unit would report a rate that means nothing.</span>
    <span class="n">progress</span> <span class="o">=</span> <span class="n">Progress</span><span class="p">(</span>
        <span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="nb">len</span><span class="p">(</span><span class="n">values</span><span class="p">),</span>
        <span class="n">description</span><span class="o">=</span><span class="sa">f</span><span class="s2">&quot;Sweep over </span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">unit</span><span class="o">=</span><span class="s2">&quot;points&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="k">for</span> <span class="n">value</span> <span class="ow">in</span> <span class="n">values</span><span class="p">:</span>
        <span class="k">for</span> <span class="n">mean_type</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">:</span>
            <span class="k">for</span> <span class="n">use_autograd</span> <span class="ow">in</span> <span class="p">(</span><span class="kc">False</span><span class="p">,</span> <span class="kc">True</span><span class="p">):</span>
                <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;iterations&quot;</span><span class="p">:</span>
                    <span class="c1"># Only the geometric mean has a fixed point to unroll; the</span>
                    <span class="c1"># closed-form means do not depend on this axis at all.</span>
                    <span class="k">if</span> <span class="n">mean_type</span> <span class="o">!=</span> <span class="s2">&quot;affine_invariant&quot;</span><span class="p">:</span>
                        <span class="k">continue</span>
                    <span class="n">shape</span> <span class="o">=</span> <span class="nb">dict</span><span class="p">(</span>
                        <span class="n">n_features</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">n_features</span><span class="p">,</span>
                        <span class="n">batch_size</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">batch_size</span><span class="p">,</span>
                        <span class="n">depth</span><span class="o">=</span><span class="mi">1</span><span class="p">,</span>
                    <span class="p">)</span>
                    <span class="n">args</span><span class="o">.</span><span class="n">n_iterations</span> <span class="o">=</span> <span class="nb">int</span><span class="p">(</span><span class="n">value</span><span class="p">)</span>
                <span class="k">else</span><span class="p">:</span>
                    <span class="n">shape</span> <span class="o">=</span> <span class="n">SWEEPS</span><span class="p">[</span><span class="n">name</span><span class="p">][</span><span class="mi">1</span><span class="p">](</span><span class="n">value</span><span class="p">,</span> <span class="n">args</span><span class="p">)</span>
                <span class="n">measurement</span> <span class="o">=</span> <span class="n">one_measurement</span><span class="p">(</span>
                    <span class="n">mean_type</span><span class="o">=</span><span class="n">mean_type</span><span class="p">,</span> <span class="n">use_autograd</span><span class="o">=</span><span class="n">use_autograd</span><span class="p">,</span>
                    <span class="n">args</span><span class="o">=</span><span class="n">args</span><span class="p">,</span> <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">,</span> <span class="o">**</span><span class="n">shape</span><span class="p">,</span>
                <span class="p">)</span>
                <span class="n">measurement</span><span class="o">.</span><span class="n">update</span><span class="p">(</span>
                    <span class="n">value</span><span class="o">=</span><span class="n">value</span><span class="p">,</span> <span class="n">mean_type</span><span class="o">=</span><span class="n">mean_type</span><span class="p">,</span> <span class="n">use_autograd</span><span class="o">=</span><span class="n">use_autograd</span>
                <span class="p">)</span>
                <span class="n">records</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">measurement</span><span class="p">)</span>
        <span class="n">progress</span><span class="o">.</span><span class="n">step</span><span class="p">()</span>
    <span class="n">progress</span><span class="o">.</span><span class="n">done</span><span class="p">()</span>
    <span class="k">return</span> <span class="n">records</span>


<span class="k">def</span><span class="w"> </span><span class="nf">draw</span><span class="p">(</span><span class="n">records</span><span class="p">,</span> <span class="n">axis_label</span><span class="p">,</span> <span class="n">args</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Two panels: retained memory on the left, wall time on the right.&quot;&quot;&quot;</span>
    <span class="n">fig</span><span class="p">,</span> <span class="n">axes</span> <span class="o">=</span> <span class="n">plt</span><span class="o">.</span><span class="n">subplots</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">,</span> <span class="n">figsize</span><span class="o">=</span><span class="p">(</span><span class="mf">3.4</span> <span class="o">*</span> <span class="mi">2</span><span class="p">,</span> <span class="mf">3.4</span><span class="p">))</span>
    <span class="n">values</span> <span class="o">=</span> <span class="nb">sorted</span><span class="p">({</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;value&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">})</span>

    <span class="k">for</span> <span class="n">position</span><span class="p">,</span> <span class="n">mean_type</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">):</span>
        <span class="k">for</span> <span class="n">use_autograd</span><span class="p">,</span> <span class="n">style</span><span class="p">,</span> <span class="n">marker</span> <span class="ow">in</span> <span class="p">((</span><span class="kc">False</span><span class="p">,</span> <span class="s2">&quot;-&quot;</span><span class="p">,</span> <span class="s2">&quot;o&quot;</span><span class="p">),</span> <span class="p">(</span><span class="kc">True</span><span class="p">,</span> <span class="s2">&quot;--&quot;</span><span class="p">,</span> <span class="s2">&quot;s&quot;</span><span class="p">)):</span>
            <span class="n">selected</span> <span class="o">=</span> <span class="p">[</span>
                <span class="n">record</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span>
                <span class="k">if</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;mean_type&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="n">mean_type</span>
                <span class="ow">and</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;use_autograd&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="n">use_autograd</span>
            <span class="p">]</span>
            <span class="k">if</span> <span class="ow">not</span> <span class="n">selected</span><span class="p">:</span>
                <span class="k">continue</span>
            <span class="n">selected</span><span class="o">.</span><span class="n">sort</span><span class="p">(</span><span class="n">key</span><span class="o">=</span><span class="k">lambda</span> <span class="n">record</span><span class="p">:</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;value&quot;</span><span class="p">])</span>
            <span class="n">label</span> <span class="o">=</span> <span class="p">(</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">MEANS</span><span class="p">[</span><span class="n">mean_type</span><span class="p">]</span><span class="si">}</span><span class="s2">, &quot;</span>
                <span class="o">+</span> <span class="p">(</span><span class="s2">&quot;autograd&quot;</span> <span class="k">if</span> <span class="n">use_autograd</span> <span class="k">else</span> <span class="s2">&quot;manuel&quot;</span><span class="p">)</span>
            <span class="p">)</span>
            <span class="n">axes</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span><span class="o">.</span><span class="n">plot</span><span class="p">(</span>
                <span class="p">[</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;value&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">selected</span><span class="p">],</span>
                <span class="p">[</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;graph_bytes&quot;</span><span class="p">]</span> <span class="o">/</span> <span class="mi">2</span><span class="o">**</span><span class="mi">20</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">selected</span><span class="p">],</span>
                <span class="n">color</span><span class="o">=</span><span class="sa">f</span><span class="s2">&quot;C</span><span class="si">{</span><span class="n">position</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">linestyle</span><span class="o">=</span><span class="n">style</span><span class="p">,</span> <span class="n">marker</span><span class="o">=</span><span class="n">marker</span><span class="p">,</span> <span class="n">markersize</span><span class="o">=</span><span class="mi">3</span><span class="p">,</span>
                <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.3</span><span class="p">,</span> <span class="n">label</span><span class="o">=</span><span class="n">label</span><span class="p">,</span>
            <span class="p">)</span>
            <span class="n">axes</span><span class="p">[</span><span class="mi">1</span><span class="p">]</span><span class="o">.</span><span class="n">plot</span><span class="p">(</span>
                <span class="p">[</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;value&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">selected</span><span class="p">],</span>
                <span class="p">[</span><span class="mf">1e3</span> <span class="o">*</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;time&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">selected</span><span class="p">],</span>
                <span class="n">color</span><span class="o">=</span><span class="sa">f</span><span class="s2">&quot;C</span><span class="si">{</span><span class="n">position</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">linestyle</span><span class="o">=</span><span class="n">style</span><span class="p">,</span> <span class="n">marker</span><span class="o">=</span><span class="n">marker</span><span class="p">,</span> <span class="n">markersize</span><span class="o">=</span><span class="mi">3</span><span class="p">,</span>
                <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.3</span><span class="p">,</span> <span class="n">label</span><span class="o">=</span><span class="n">label</span><span class="p">,</span>
            <span class="p">)</span>

    <span class="k">for</span> <span class="n">axis</span><span class="p">,</span> <span class="n">ylabel</span> <span class="ow">in</span> <span class="nb">zip</span><span class="p">(</span><span class="n">axes</span><span class="p">,</span> <span class="p">(</span><span class="s2">&quot;mémoire retenue (Mio)&quot;</span><span class="p">,</span> <span class="s2">&quot;temps (ms)&quot;</span><span class="p">)):</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_xscale</span><span class="p">(</span><span class="s2">&quot;log&quot;</span><span class="p">)</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_yscale</span><span class="p">(</span><span class="s2">&quot;log&quot;</span><span class="p">)</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_xlabel</span><span class="p">(</span><span class="n">axis_label</span><span class="p">)</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_ylabel</span><span class="p">(</span><span class="n">ylabel</span><span class="p">)</span>
    <span class="n">axes</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span><span class="o">.</span><span class="n">legend</span><span class="p">()</span>
    <span class="n">fig</span><span class="o">.</span><span class="n">tight_layout</span><span class="p">()</span>
    <span class="k">return</span> <span class="n">fig</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">parser</span> <span class="o">=</span> <span class="n">argparse</span><span class="o">.</span><span class="n">ArgumentParser</span><span class="p">(</span>
        <span class="s2">&quot;Time and memory of the batch-norm layer, hand-written backward against &quot;</span>
        <span class="s2">&quot;automatic differentiation.&quot;</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--sweep&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;size&quot;</span><span class="p">,</span> <span class="n">choices</span><span class="o">=</span><span class="nb">sorted</span><span class="p">(</span><span class="n">SWEEPS</span><span class="p">),</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Which axis to vary. &#39;iterations&#39; is the mechanism behind the &quot;</span>
             <span class="s2">&quot;other three and is not in the article.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--values&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">None</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Points along the swept axis. Defaults per sweep: 8..512 for &quot;</span>
             <span class="s2">&quot;size and batch, 1..32 for depth, 1..20 for iterations.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--means&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="nb">sorted</span><span class="p">(</span><span class="n">MEANS</span><span class="p">),</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Means to compare. The article compares the geometric one with GAH.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--n_features&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">64</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Matrix size, when it is not the swept axis.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--batch_size&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">64</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Batch size, when it is not the swept axis.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--n_iterations&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">5</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Fixed-point iterations of the geometric mean, when not swept.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--cond&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">1e5</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Condition number of the drawn matrices, as in the article.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--n_repeats&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">5</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Passes averaged at each point.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--storage_path&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;outputs/batchnorm_cost&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Output directory for LaTeX exports (injected by qanat, or set manually).&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--show-interactive&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="s2">&quot;store_true&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Show plots interactively with matplotlib.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--export&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="n">argparse</span><span class="o">.</span><span class="n">BooleanOptionalAction</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">True</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Save TikZ/PGFPlots figure (.tex) (default: True).&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--axis_width&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;0.45</span><span class="se">\\</span><span class="s2">textwidth&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Width of a single panel in the exported PGFPlots figure.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--axis_height&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;4.6cm&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Height of a single panel in the exported PGFPlots figure.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--device&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;cpu&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Compute device: cpu or cuda. On cuda the allocator peak is &quot;</span>
             <span class="s2">&quot;reported alongside the retained-graph measurement.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--seed&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">42</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Base seed.&quot;</span><span class="p">)</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">show_interactive</span><span class="p">:</span>
        <span class="n">apply_style</span><span class="p">()</span>

    <span class="n">os</span><span class="o">.</span><span class="n">makedirs</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="n">exist_ok</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">device</span> <span class="o">==</span> <span class="s2">&quot;mps&quot;</span><span class="p">:</span>
        <span class="k">raise</span> <span class="ne">SystemExit</span><span class="p">(</span>
            <span class="s2">&quot;MPS cannot run this study: no float64, and linalg.eigh is not &quot;</span>
            <span class="s2">&quot;implemented for it. Use --device cpu or --device cuda.&quot;</span>
        <span class="p">)</span>
    <span class="n">device</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">device</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">device</span><span class="p">)</span>
    <span class="n">dtype</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">float64</span>

    <span class="n">defaults</span> <span class="o">=</span> <span class="p">{</span>
        <span class="s2">&quot;size&quot;</span><span class="p">:</span> <span class="p">[</span><span class="mi">8</span><span class="p">,</span> <span class="mi">16</span><span class="p">,</span> <span class="mi">32</span><span class="p">,</span> <span class="mi">64</span><span class="p">,</span> <span class="mi">128</span><span class="p">,</span> <span class="mi">256</span><span class="p">,</span> <span class="mi">512</span><span class="p">],</span>
        <span class="s2">&quot;batch&quot;</span><span class="p">:</span> <span class="p">[</span><span class="mi">8</span><span class="p">,</span> <span class="mi">16</span><span class="p">,</span> <span class="mi">32</span><span class="p">,</span> <span class="mi">64</span><span class="p">,</span> <span class="mi">128</span><span class="p">,</span> <span class="mi">256</span><span class="p">,</span> <span class="mi">512</span><span class="p">],</span>
        <span class="s2">&quot;depth&quot;</span><span class="p">:</span> <span class="p">[</span><span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">,</span> <span class="mi">4</span><span class="p">,</span> <span class="mi">8</span><span class="p">,</span> <span class="mi">16</span><span class="p">,</span> <span class="mi">32</span><span class="p">],</span>
        <span class="s2">&quot;iterations&quot;</span><span class="p">:</span> <span class="p">[</span><span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">,</span> <span class="mi">5</span><span class="p">,</span> <span class="mi">10</span><span class="p">,</span> <span class="mi">20</span><span class="p">],</span>
    <span class="p">}</span>
    <span class="n">values</span> <span class="o">=</span> <span class="n">args</span><span class="o">.</span><span class="n">values</span> <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">values</span> <span class="ow">is</span> <span class="ow">not</span> <span class="kc">None</span> <span class="k">else</span> <span class="n">defaults</span><span class="p">[</span><span class="n">args</span><span class="o">.</span><span class="n">sweep</span><span class="p">]</span>
    <span class="n">values</span> <span class="o">=</span> <span class="p">[</span><span class="nb">int</span><span class="p">(</span><span class="n">value</span><span class="p">)</span> <span class="k">for</span> <span class="n">value</span> <span class="ow">in</span> <span class="n">values</span><span class="p">]</span>

    <span class="n">records</span> <span class="o">=</span> <span class="n">run_sweep</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">sweep</span><span class="p">,</span> <span class="n">values</span><span class="p">,</span> <span class="n">args</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">)</span>

    <span class="n">axis_label</span><span class="p">,</span> <span class="n">_</span> <span class="o">=</span> <span class="n">SWEEPS</span><span class="p">[</span><span class="n">args</span><span class="o">.</span><span class="n">sweep</span><span class="p">]</span>
    <span class="n">figure</span> <span class="o">=</span> <span class="n">draw</span><span class="p">(</span><span class="n">records</span><span class="p">,</span> <span class="n">axis_label</span><span class="p">,</span> <span class="n">args</span><span class="p">)</span>

    <span class="c1"># ---- Digest ------------------------------------------------------------</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;sweep = </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">sweep</span><span class="si">}</span><span class="s2">, device = </span><span class="si">{</span><span class="n">device</span><span class="si">}</span><span class="s2">, cond = </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">cond</span><span class="si">:</span><span class="s2">g</span><span class="si">}</span><span class="s2">, &quot;</span>
          <span class="sa">f</span><span class="s2">&quot;n_repeats = </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_repeats</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="s1">&#39;valeur&#39;</span><span class="si">:</span><span class="s2">&gt;8s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;moyenne&#39;</span><span class="si">:</span><span class="s2">&gt;32s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;mem manuel&#39;</span><span class="si">:</span><span class="s2">&gt;12s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;mem auto&#39;</span><span class="si">:</span><span class="s2">&gt;11s</span><span class="si">}</span><span class="s2"> &quot;</span>
          <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="s1">&#39;rapport&#39;</span><span class="si">:</span><span class="s2">&gt;8s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;t manuel&#39;</span><span class="si">:</span><span class="s2">&gt;10s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;t auto&#39;</span><span class="si">:</span><span class="s2">&gt;9s</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="k">for</span> <span class="n">value</span> <span class="ow">in</span> <span class="n">values</span><span class="p">:</span>
        <span class="k">for</span> <span class="n">mean_type</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">:</span>
            <span class="n">pair</span> <span class="o">=</span> <span class="p">{</span>
                <span class="n">record</span><span class="p">[</span><span class="s2">&quot;use_autograd&quot;</span><span class="p">]:</span> <span class="n">record</span>
                <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span>
                <span class="k">if</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;value&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="n">value</span> <span class="ow">and</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;mean_type&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="n">mean_type</span>
            <span class="p">}</span>
            <span class="k">if</span> <span class="nb">len</span><span class="p">(</span><span class="n">pair</span><span class="p">)</span> <span class="o">!=</span> <span class="mi">2</span><span class="p">:</span>
                <span class="k">continue</span>
            <span class="n">manual</span><span class="p">,</span> <span class="n">auto</span> <span class="o">=</span> <span class="n">pair</span><span class="p">[</span><span class="kc">False</span><span class="p">],</span> <span class="n">pair</span><span class="p">[</span><span class="kc">True</span><span class="p">]</span>
            <span class="nb">print</span><span class="p">(</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">value</span><span class="si">:</span><span class="s2">8d</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">mean_type</span><span class="si">:</span><span class="s2">&gt;32s</span><span class="si">}</span><span class="s2"> &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">manual</span><span class="p">[</span><span class="s1">&#39;graph_bytes&#39;</span><span class="p">]</span><span class="w"> </span><span class="o">/</span><span class="w"> </span><span class="mi">2</span><span class="o">**</span><span class="mi">20</span><span class="si">:</span><span class="s2">11.2f</span><span class="si">}</span><span class="s2">M &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">auto</span><span class="p">[</span><span class="s1">&#39;graph_bytes&#39;</span><span class="p">]</span><span class="w"> </span><span class="o">/</span><span class="w"> </span><span class="mi">2</span><span class="o">**</span><span class="mi">20</span><span class="si">:</span><span class="s2">10.2f</span><span class="si">}</span><span class="s2">M &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">auto</span><span class="p">[</span><span class="s1">&#39;graph_bytes&#39;</span><span class="p">]</span><span class="w"> </span><span class="o">/</span><span class="w"> </span><span class="n">manual</span><span class="p">[</span><span class="s1">&#39;graph_bytes&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">7.2f</span><span class="si">}</span><span class="s2">x &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="mf">1e3</span><span class="w"> </span><span class="o">*</span><span class="w"> </span><span class="n">manual</span><span class="p">[</span><span class="s1">&#39;time&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">9.1f</span><span class="si">}</span><span class="s2">ms </span><span class="si">{</span><span class="mf">1e3</span><span class="w"> </span><span class="o">*</span><span class="w"> </span><span class="n">auto</span><span class="p">[</span><span class="s1">&#39;time&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">8.1f</span><span class="si">}</span><span class="s2">ms&quot;</span>
            <span class="p">)</span>

    <span class="n">np</span><span class="o">.</span><span class="n">savez</span><span class="p">(</span>
        <span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="s2">&quot;results.npz&quot;</span><span class="p">),</span>
        <span class="n">sweep</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">sweep</span><span class="p">,</span>
        <span class="n">values</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;value&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]),</span>
        <span class="n">mean_types</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;mean_type&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]),</span>
        <span class="n">use_autograd</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;use_autograd&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]),</span>
        <span class="n">graph_bytes</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;graph_bytes&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]),</span>
        <span class="n">peak_bytes</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;peak_bytes&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]),</span>
        <span class="n">times</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;time&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]),</span>
    <span class="p">)</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">export</span><span class="p">:</span>
        <span class="n">figure_path</span> <span class="o">=</span> <span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span>
            <span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="sa">f</span><span class="s2">&quot;batchnorm_cost_</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">sweep</span><span class="si">}</span><span class="s2">.tex&quot;</span>
        <span class="p">)</span>
        <span class="n">save_tikz</span><span class="p">(</span>
            <span class="n">figure_path</span><span class="p">,</span>
            <span class="n">axis_width</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">axis_width</span><span class="p">,</span>
            <span class="n">axis_height</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">axis_height</span><span class="p">,</span>
        <span class="p">)</span>
        <span class="n">write_prov_sidecar</span><span class="p">(</span><span class="n">figure_path</span><span class="p">,</span> <span class="n">args</span><span class="p">)</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">show_interactive</span><span class="p">:</span>
        <span class="n">plt</span><span class="o">.</span><span class="n">show</span><span class="p">()</span>
</pre></div>

</div>
</details>

## Parameters

<div class="params">
<div class="param">
<div class="param-head">
<span class="param-flag">--sweep</span><span class="param-type">str</span><span class="param-default">default <b>size</b></span>
</div>
<p class="param-help">Which axis to vary. &#x27;iterations&#x27; is the mechanism behind the other three and is not in the article.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--values</span><span class="param-type">float</span>
</div>
<p class="param-help">Points along the swept axis. Defaults per sweep: 8..512 for size and batch, 1..32 for depth, 1..20 for iterations.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--means</span><span class="param-type">str</span>
</div>
<p class="param-help">Means to compare. The article compares the geometric one with GAH.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n_features</span><span class="param-type">int</span><span class="param-default">default <b>64</b></span>
</div>
<p class="param-help">Matrix size, when it is not the swept axis.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--batch_size</span><span class="param-type">int</span><span class="param-default">default <b>64</b></span>
</div>
<p class="param-help">Batch size, when it is not the swept axis.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n_iterations</span><span class="param-type">int</span><span class="param-default">default <b>5</b></span>
</div>
<p class="param-help">Fixed-point iterations of the geometric mean, when not swept.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--cond</span><span class="param-type">float</span><span class="param-default">default <b>100000.0</b></span>
</div>
<p class="param-help">Condition number of the drawn matrices, as in the article.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n_repeats</span><span class="param-type">int</span><span class="param-default">default <b>5</b></span>
</div>
<p class="param-help">Passes averaged at each point.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--storage_path</span><span class="param-type">str</span><span class="param-default">default <b>outputs/batchnorm_cost</b></span>
</div>
<p class="param-help">Output directory for LaTeX exports (injected by qanat, or set manually).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--show-interactive</span><span class="param-type">flag</span>
</div>
<p class="param-help">Show plots interactively with matplotlib.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--export</span><span class="param-default">default <b>True</b></span>
</div>
<p class="param-help">Save TikZ/PGFPlots figure (.tex) (default: True).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--axis_width</span><span class="param-type">str</span><span class="param-default">default <b>0.45\textwidth</b></span>
</div>
<p class="param-help">Width of a single panel in the exported PGFPlots figure.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--axis_height</span><span class="param-type">str</span><span class="param-default">default <b>4.6cm</b></span>
</div>
<p class="param-help">Height of a single panel in the exported PGFPlots figure.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--device</span><span class="param-type">str</span><span class="param-default">default <b>cpu</b></span>
</div>
<p class="param-help">Compute device: cpu or cuda. On cuda the allocator peak is reported alongside the retained-graph measurement.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--seed</span><span class="param-type">int</span><span class="param-default">default <b>42</b></span>
</div>
<p class="param-help">Base seed.</p>
</div>
</div>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_batchnorm_cost.batch.json" data-title="spdnet_batchnorm_cost — batch"></div>
<details class="exp-params" open>
<summary>commands · cout-bn (4)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep size --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep batch --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep depth --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep iterations --device cuda</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">sweep = batch, device = cuda, cond = 100000, n_repeats = 5
  valeur                          moyenne   mem manuel    mem auto  rapport   t manuel    t auto
       8                 affine_invariant        1.57M       2.34M    1.50x      32.2ms     32.9ms
       8                       arithmetic        0.19M       0.29M    1.54x       3.6ms      3.8ms
       8                bures_wasserstein        2.86M       3.56M    1.25x     659.9ms    660.4ms
       8    geometric_arithmetic_harmonic        0.28M       0.58M    2.10x      16.1ms     13.9ms
       8                         harmonic        0.24M       0.39M    1.66x       5.9ms      7.1ms
       8                    log_euclidean        0.26M       0.44M    1.69x      11.4ms     11.6ms
      16                 affine_invariant        1.03M       2.79M    2.70x      35.1ms     34.4ms
      16                       arithmetic        0.33M       0.54M    1.62x       3.6ms      3.6ms
      16                bures_wasserstein        4.45M       5.63M    1.26x    1272.7ms   1273.2ms
      16    geometric_arithmetic_harmonic        0.47M       0.83M    1.77x      15.2ms     12.3ms
      16                         harmonic        0.47M       0.75M    1.60x       5.0ms      5.4ms
      16                    log_euclidean        0.45M       0.77M    1.72x      11.9ms     11.8ms
      32                 affine_invariant        1.82M       5.07M    2.79x      41.3ms     40.7ms
      32                       arithmetic        0.63M       1.04M    1.64x       3.9ms      3.9ms
      32                bures_wasserstein        8.70M      11.00M    1.26x    2508.8ms   2509.6ms
      32    geometric_arithmetic_harmonic        0.89M       1.53M    1.73x      15.6ms     13.0ms
      32                         harmonic        0.84M       1.47M    1.75x       5.6ms      6.1ms
      32                    log_euclidean        0.85M       1.46M    1.72x      13.1ms     13.1ms
      64                 affine_invariant        3.42M       9.56M    2.79x      53.7ms     53.2ms
      64                       arithmetic        1.23M       2.04M    1.66x       4.2ms      4.3ms
      64                bures_wasserstein       17.11M      21.62M    1.26x    4966.2ms   4967.0ms
      64    geometric_arithmetic_harmonic        1.68M       2.93M    1.74x      16.2ms     13.9ms
      64                         harmonic        1.64M       2.85M    1.73x       6.2ms      7.0ms
      64                    log_euclidean        1.65M       2.88M    1.74x      15.7ms     15.8ms
     128                 affine_invariant        6.74M      18.91M    2.81x      79.1ms     78.8ms
     128                       arithmetic        2.43M       4.04M    1.66x       5.3ms      5.6ms
     128                bures_wasserstein       34.06M      43.03M    1.26x    9950.7ms   9952.3ms
     128    geometric_arithmetic_harmonic        3.29M       5.71M    1.74x      18.0ms     16.4ms
     128                         harmonic        3.26M       5.66M    1.74x       7.9ms      9.5ms
     128                    log_euclidean        3.28M       5.69M    1.74x      21.1ms     21.4ms
     256                 affine_invariant       13.13M      37.67M    2.87x     130.2ms    129.4ms
     256                       arithmetic        4.83M       8.04M    1.66x       7.3ms      7.9ms
     256                bures_wasserstein       68.05M      85.93M    1.26x   19895.7ms  19898.7ms
     256    geometric_arithmetic_harmonic        6.47M      11.31M    1.75x      21.0ms     20.6ms
     256                         harmonic        6.44M      11.24M    1.74x      11.1ms     13.7ms
     256                    log_euclidean        6.49M      11.31M    1.74x      32.0ms     32.4ms
     512                 affine_invariant       26.23M      74.82M    2.85x     230.1ms    227.1ms
     512                       arithmetic        9.63M      16.04M    1.67x      12.0ms     12.7ms
     512                bures_wasserstein      135.69M     171.32M    1.26x   39889.3ms  39895.4ms
     512    geometric_arithmetic_harmonic       12.88M      22.54M    1.75x      28.3ms     29.9ms
     512                         harmonic       12.85M      22.44M    1.75x      18.2ms     23.0ms
     512                    log_euclidean       13.01M      22.56M    1.73x      53.4ms     53.7ms
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.32ms
Installed 1 package in 2ms
</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_batchnorm_cost.depth.json" data-title="spdnet_batchnorm_cost — depth"></div>
<details class="exp-params" open>
<summary>commands · cout-bn (4)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep size --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep batch --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep depth --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep iterations --device cuda</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">sweep = depth, device = cuda, cond = 100000, n_repeats = 5
  valeur                          moyenne   mem manuel    mem auto  rapport   t manuel    t auto
       1                 affine_invariant        3.65M       9.57M    2.62x      54.6ms     53.3ms
       1                       arithmetic        1.25M       2.05M    1.64x       4.2ms      4.3ms
       1                bures_wasserstein       17.14M      21.62M    1.26x    4965.9ms   4967.3ms
       1    geometric_arithmetic_harmonic        1.68M       2.94M    1.75x      16.2ms     13.9ms
       1                         harmonic        1.64M       2.84M    1.74x       6.1ms      7.0ms
       1                    log_euclidean        1.66M       2.88M    1.74x      15.6ms     15.8ms
       2                 affine_invariant        6.46M      19.08M    2.95x     107.0ms    106.2ms
       2                       arithmetic        2.06M       3.68M    1.78x       8.0ms      8.3ms
       2                bures_wasserstein       33.83M      43.17M    1.28x    9829.8ms   9832.0ms
       2    geometric_arithmetic_harmonic        2.98M       5.46M    1.83x      31.9ms     27.3ms
       2                         harmonic        2.88M       5.31M    1.84x      12.2ms     13.9ms
       2                    log_euclidean        2.88M       5.34M    1.85x      31.1ms     31.3ms
       4                 affine_invariant       12.64M      37.39M    2.96x     213.7ms    212.1ms
       4                       arithmetic        3.73M       6.95M    1.86x      15.5ms     16.2ms
       4                bures_wasserstein       67.20M      85.49M    1.27x   19600.3ms  19605.2ms
       4    geometric_arithmetic_harmonic        5.49M      10.53M    1.92x      63.2ms     54.1ms
       4                         harmonic        5.36M      10.21M    1.91x      24.2ms     27.7ms
       4                    log_euclidean        5.40M      10.29M    1.91x      62.0ms     62.5ms
       8                 affine_invariant       24.82M      74.27M    2.99x     425.7ms    423.1ms
       8                       arithmetic        7.05M      13.51M    1.92x      30.7ms     32.0ms
       8                bures_wasserstein      134.10M     170.17M    1.27x   39143.0ms  39152.6ms
       8    geometric_arithmetic_harmonic       10.53M      20.57M    1.95x     126.1ms    107.9ms
       8                         harmonic       10.31M      20.01M    1.94x      48.3ms     55.4ms
       8                    log_euclidean       10.38M      20.12M    1.94x     123.7ms    124.8ms
      16                 affine_invariant       49.01M     149.87M    3.06x     849.3ms    851.3ms
      16                       arithmetic       13.74M      26.62M    1.94x      61.0ms     63.7ms
      16                bures_wasserstein      268.14M     340.35M    1.27x   78225.8ms  78245.5ms
      16    geometric_arithmetic_harmonic       20.66M      40.73M    1.97x     252.0ms    215.3ms
      16                         harmonic       20.21M      39.62M    1.96x      96.6ms    110.8ms
      16                    log_euclidean       20.32M      39.84M    1.96x     247.2ms    249.6ms
      32                 affine_invariant       97.15M     299.23M    3.08x    1695.5ms   1694.0ms
      32                       arithmetic       27.04M      52.87M    1.96x     121.4ms    126.9ms
      32                bures_wasserstein      536.60M     682.52M    1.27x  156392.1ms 156441.9ms
      32    geometric_arithmetic_harmonic       40.84M      80.89M    1.98x     502.7ms    430.5ms
      32                         harmonic       40.04M      78.82M    1.97x     193.2ms    221.4ms
      32                    log_euclidean       40.25M      79.32M    1.97x     494.3ms    499.2ms
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.23ms
Installed 1 package in 2ms
</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_batchnorm_cost.iterations.json" data-title="spdnet_batchnorm_cost — iterations"></div>
<details class="exp-params" open>
<summary>commands · cout-bn (4)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep size --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep batch --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep depth --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep iterations --device cuda</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">sweep = iterations, device = cuda, cond = 100000, n_repeats = 5
  valeur                          moyenne   mem manuel    mem auto  rapport   t manuel    t auto
       1                 affine_invariant        1.75M       2.96M    1.69x      17.1ms     15.9ms
       2                 affine_invariant        2.12M       4.56M    2.15x      25.5ms     25.2ms
       5                 affine_invariant        3.48M       9.60M    2.76x      53.6ms     53.2ms
      10                 affine_invariant        5.64M      18.13M    3.21x     100.4ms     99.8ms
      20                 affine_invariant       10.07M      34.99M    3.47x     193.9ms    193.2ms
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.24ms
Installed 1 package in 2ms
</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_batchnorm_cost.size.json" data-title="spdnet_batchnorm_cost — size"></div>
<details class="exp-params" open>
<summary>commands · cout-bn (4)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep size --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep batch --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep depth --device cuda
uv run python 4-deeplearning/batchnorm_cost/main.py --sweep iterations --device cuda</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">sweep = size, device = cuda, cond = 100000, n_repeats = 5
  valeur                          moyenne   mem manuel    mem auto  rapport   t manuel    t auto
       8                 affine_invariant        0.15M       0.17M    1.10x       7.8ms      8.2ms
       8                       arithmetic        0.02M       0.03M    1.64x       1.3ms      1.4ms
       8                bures_wasserstein        0.58M       0.52M    0.91x      17.8ms     17.6ms
       8    geometric_arithmetic_harmonic        0.03M       0.05M    1.74x       3.7ms      3.4ms
       8                         harmonic        0.03M       0.04M    1.74x       1.9ms      2.1ms
       8                    log_euclidean        0.03M       0.05M    1.74x       2.7ms      2.6ms
      16                 affine_invariant        0.23M       0.64M    2.78x      10.8ms     12.7ms
      16                       arithmetic        0.08M       0.13M    1.65x       1.6ms      2.1ms
      16                bures_wasserstein        1.12M       1.41M    1.26x      31.2ms     32.1ms
      16    geometric_arithmetic_harmonic        0.10M       0.18M    1.76x       5.0ms      4.6ms
      16                         harmonic        0.10M       0.18M    1.73x       2.2ms      2.9ms
      16                    log_euclidean        0.10M       0.18M    1.76x       3.7ms      4.1ms
      32                 affine_invariant        0.87M       2.41M    2.77x      18.3ms     18.0ms
      32                       arithmetic        0.31M       0.51M    1.66x       1.9ms      1.8ms
      32                bures_wasserstein        4.31M       5.46M    1.27x      74.9ms     74.9ms
      32    geometric_arithmetic_harmonic        0.42M       0.74M    1.75x       6.9ms      5.7ms
      32                         harmonic        0.41M       0.71M    1.74x       2.8ms      3.0ms
      32                    log_euclidean        0.42M       0.73M    1.74x       5.9ms      5.7ms
      64                 affine_invariant        3.50M       9.57M    2.74x      53.4ms     53.0ms
      64                       arithmetic        1.24M       2.04M    1.65x       4.1ms      4.3ms
      64                bures_wasserstein       17.21M      21.73M    1.26x    4951.1ms   4961.0ms
      64    geometric_arithmetic_harmonic        1.67M       2.95M    1.76x      16.1ms     13.8ms
      64                         harmonic        1.64M       2.85M    1.74x       6.1ms      7.0ms
      64                    log_euclidean        1.67M       2.88M    1.72x      15.6ms     15.7ms
     128                 affine_invariant       13.82M      38.26M    2.77x     214.0ms    214.7ms
     128                       arithmetic        4.95M       8.18M    1.65x      17.1ms     18.1ms
     128                bures_wasserstein       68.83M      86.64M    1.26x   13755.2ms  13775.4ms
     128    geometric_arithmetic_harmonic        6.73M      11.70M    1.74x      51.6ms     47.3ms
     128                         harmonic        6.63M      11.40M    1.72x      24.0ms     28.5ms
     128                    log_euclidean        6.64M      11.43M    1.72x      58.9ms     60.1ms
     256                 affine_invariant       54.73M     152.16M    2.78x     844.3ms    849.9ms
     256                       arithmetic       19.70M      32.60M    1.65x      79.3ms     84.0ms
     256                bures_wasserstein      317.33M     344.21M    1.08x   40895.3ms  40958.5ms
     256    geometric_arithmetic_harmonic       26.90M      46.70M    1.74x     154.8ms    168.0ms
     256                         harmonic       26.20M      45.80M    1.75x     109.7ms    136.3ms
     256                    log_euclidean       26.63M      45.85M    1.72x     206.7ms    214.6ms
     512                 affine_invariant      222.26M     608.13M    2.74x    4884.0ms   5061.0ms
     512                       arithmetic       79.20M     130.40M    1.65x     545.9ms    602.3ms
     512                bures_wasserstein     1092.66M    1376.22M    1.26x  127483.5ms 128362.7ms
     512    geometric_arithmetic_harmonic      107.20M     187.61M    1.75x     838.6ms   1020.0ms
     512                         harmonic      104.80M     182.00M    1.74x     725.1ms    935.1ms
     512                    log_euclidean      105.25M     183.71M    1.75x    1152.8ms   1244.2ms
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.27ms
Installed 1 package in 2ms
</div>
</details>
</div>

## Config

`4-deeplearning/experiments/spdnet_batchnorm_cost.yaml`

<a class="back-link" href="../../chapters/4-deeplearning/">← All experiments in 4 · Deep Learning</a>
