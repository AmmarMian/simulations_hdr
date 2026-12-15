<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/4-deeplearning/">4 · Deep Learning</a>
<span class="sep">/</span>
<span class="here">spdnet_real_backward</span>
</nav>

# spdnet_real_backward

One forward and backward pass of BiMap-BatchNorm-ReEig-LogEig at the sizes of HDM05 and HyperLeaf, hand-written backward against autograd (NaN, out of memory or neither)

**Tags:** `deeplearning`  `spdnet`  `batchnorm`  `autograd`

## Run

```sh
uv run python 4-deeplearning/batchnorm_cost/real_backward.py
```

<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/4-deeplearning/batchnorm_cost/real_backward.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">150 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">4-deeplearning/batchnorm_cost/real_backward.py</p>
<div class="highlight"><pre><span></span><span class="c1"># Does automatic differentiation fail at the sizes of the real datasets?</span>
<span class="c1">#</span>
<span class="c1"># The chapter states that on HyperLeaf (and on Rices90, dropped since) the</span>
<span class="c1"># batch-norm network could only be trained with the hand-written backward,</span>
<span class="c1"># automatic differentiation &quot;failing&quot;. main.py measures what autograd retains on</span>
<span class="c1"># random matrices; this script settles what &quot;failing&quot; means on the real data:</span>
<span class="c1"># NaN or infinite gradients, an out-of-memory error, or neither.</span>
<span class="c1">#</span>
<span class="c1"># Model: the first stage of the 2-BiMap SPDnet of the benchmark,</span>
<span class="c1"># BiMap(p -&gt; h) -&gt; BatchNorm(mean) -&gt; ReEig -&gt; LogEig -&gt; Linear, one forward and</span>
<span class="c1"># one backward pass per batch, on --n-batches batches drawn from the dataset,</span>
<span class="c1"># with every layer either on its manual backward (use_autograd=False) or on</span>
<span class="c1"># autograd (use_autograd=True), same weights, same batch. Recorded per</span>
<span class="c1"># (dataset, dtype, width h, mean, path): outcome (ok / nan / oom / error), CUDA</span>
<span class="c1"># allocator peak, time, and the relative difference between the two gradients</span>
<span class="c1"># of the BiMap weight when both paths succeed.</span>
<span class="c1">#</span>
<span class="c1"># Data through spdnet_datasets (main): fetch_hdm05(source=&quot;eth&quot;) downloads the</span>
<span class="c1"># ETH SPDNet matrices (603 MB); fetch_hyperleaf needs a Kaggle token and the</span>
<span class="c1"># competition rules accepted.</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">argparse</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">json</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">os</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">time</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">traceback</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">torch</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">yetanotherspdnet.nn</span><span class="w"> </span><span class="kn">import</span> <span class="n">BatchNormSPDMean</span><span class="p">,</span> <span class="n">BatchNormSPDMeanScalarVariance</span><span class="p">,</span> <span class="n">BiMap</span><span class="p">,</span> <span class="n">LogEig</span><span class="p">,</span> <span class="n">ReEig</span>

<span class="n">MEANS</span> <span class="o">=</span> <span class="p">[</span><span class="s2">&quot;arithmetic&quot;</span><span class="p">,</span> <span class="s2">&quot;harmonic&quot;</span><span class="p">,</span> <span class="s2">&quot;geometric_arithmetic_harmonic&quot;</span><span class="p">,</span> <span class="s2">&quot;log_euclidean&quot;</span><span class="p">,</span>
         <span class="s2">&quot;affine_invariant&quot;</span><span class="p">,</span> <span class="s2">&quot;bures_wasserstein&quot;</span><span class="p">]</span>


<span class="k">def</span><span class="w"> </span><span class="nf">load</span><span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">data_root</span><span class="p">):</span>
    <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;hdm05&quot;</span><span class="p">:</span>
        <span class="kn">from</span><span class="w"> </span><span class="nn">spdnet_datasets.skeleton.hdm05</span><span class="w"> </span><span class="kn">import</span> <span class="n">fetch_hdm05</span>
        <span class="n">bunch</span> <span class="o">=</span> <span class="n">fetch_hdm05</span><span class="p">(</span><span class="n">data_dir</span><span class="o">=</span><span class="n">data_root</span><span class="p">,</span> <span class="n">source</span><span class="o">=</span><span class="s2">&quot;eth&quot;</span><span class="p">)</span>
    <span class="k">elif</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;hyperleaf&quot;</span><span class="p">:</span>
        <span class="kn">from</span><span class="w"> </span><span class="nn">spdnet_datasets.hyperspectral.hyperleaf</span><span class="w"> </span><span class="kn">import</span> <span class="n">fetch_hyperleaf</span>
        <span class="n">bunch</span> <span class="o">=</span> <span class="n">fetch_hyperleaf</span><span class="p">(</span><span class="n">data_dir</span><span class="o">=</span><span class="n">data_root</span><span class="p">)</span>
    <span class="k">else</span><span class="p">:</span>
        <span class="k">raise</span> <span class="ne">ValueError</span><span class="p">(</span><span class="n">name</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">torch</span><span class="o">.</span><span class="n">as_tensor</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">asarray</span><span class="p">(</span><span class="n">bunch</span><span class="o">.</span><span class="n">covariances</span><span class="p">))</span>


<span class="k">class</span><span class="w"> </span><span class="nc">Stage</span><span class="p">(</span><span class="n">torch</span><span class="o">.</span><span class="n">nn</span><span class="o">.</span><span class="n">Module</span><span class="p">):</span>
    <span class="k">def</span><span class="w"> </span><span class="fm">__init__</span><span class="p">(</span><span class="bp">self</span><span class="p">,</span> <span class="n">p</span><span class="p">,</span> <span class="n">h</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">autograd</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="n">seed</span><span class="p">):</span>
        <span class="nb">super</span><span class="p">()</span><span class="o">.</span><span class="fm">__init__</span><span class="p">()</span>
        <span class="n">generator</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">Generator</span><span class="p">(</span><span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">)</span><span class="o">.</span><span class="n">manual_seed</span><span class="p">(</span><span class="n">seed</span><span class="p">)</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">bimap</span> <span class="o">=</span> <span class="n">BiMap</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="n">h</span><span class="p">,</span> <span class="n">use_autograd</span><span class="o">=</span><span class="n">autograd</span><span class="p">,</span> <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">,</span> <span class="n">generator</span><span class="o">=</span><span class="n">generator</span><span class="p">)</span>
        <span class="n">layer</span> <span class="o">=</span> <span class="n">BatchNormSPDMeanScalarVariance</span> <span class="k">if</span> <span class="n">mean</span> <span class="o">==</span> <span class="s2">&quot;bures_wasserstein&quot;</span> <span class="k">else</span> <span class="n">BatchNormSPDMean</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">bn</span> <span class="o">=</span> <span class="n">layer</span><span class="p">(</span><span class="n">h</span><span class="p">,</span> <span class="n">mean_type</span><span class="o">=</span><span class="n">mean</span><span class="p">,</span> <span class="n">use_autograd</span><span class="o">=</span><span class="n">autograd</span><span class="p">,</span> <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">)</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">reeig</span> <span class="o">=</span> <span class="n">ReEig</span><span class="p">(</span><span class="n">use_autograd</span><span class="o">=</span><span class="n">autograd</span><span class="p">)</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">logeig</span> <span class="o">=</span> <span class="n">LogEig</span><span class="p">(</span><span class="n">use_autograd</span><span class="o">=</span><span class="n">autograd</span><span class="p">)</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">linear</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">nn</span><span class="o">.</span><span class="n">Linear</span><span class="p">(</span><span class="n">h</span> <span class="o">*</span> <span class="n">h</span><span class="p">,</span> <span class="mi">10</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">,</span> <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">)</span>

    <span class="k">def</span><span class="w"> </span><span class="nf">forward</span><span class="p">(</span><span class="bp">self</span><span class="p">,</span> <span class="n">x</span><span class="p">):</span>
        <span class="n">x</span> <span class="o">=</span> <span class="bp">self</span><span class="o">.</span><span class="n">logeig</span><span class="p">(</span><span class="bp">self</span><span class="o">.</span><span class="n">reeig</span><span class="p">(</span><span class="bp">self</span><span class="o">.</span><span class="n">bn</span><span class="p">(</span><span class="bp">self</span><span class="o">.</span><span class="n">bimap</span><span class="p">(</span><span class="n">x</span><span class="p">))))</span>
        <span class="k">return</span> <span class="bp">self</span><span class="o">.</span><span class="n">linear</span><span class="p">(</span><span class="n">x</span><span class="o">.</span><span class="n">reshape</span><span class="p">(</span><span class="n">x</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="o">-</span><span class="mi">1</span><span class="p">))</span>


<span class="k">def</span><span class="w"> </span><span class="nf">one_pass</span><span class="p">(</span><span class="n">batch</span><span class="p">,</span> <span class="n">p</span><span class="p">,</span> <span class="n">h</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">autograd</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="n">seed</span><span class="p">):</span>
    <span class="n">torch</span><span class="o">.</span><span class="n">manual_seed</span><span class="p">(</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">model</span> <span class="o">=</span> <span class="n">Stage</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="n">h</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">autograd</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="n">seed</span><span class="p">)</span>
    <span class="k">if</span> <span class="n">device</span><span class="o">.</span><span class="n">type</span> <span class="o">==</span> <span class="s2">&quot;cuda&quot;</span><span class="p">:</span>
        <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">synchronize</span><span class="p">()</span>
        <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">reset_peak_memory_stats</span><span class="p">()</span>
    <span class="n">start</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">perf_counter</span><span class="p">()</span>
    <span class="k">try</span><span class="p">:</span>
        <span class="n">out</span> <span class="o">=</span> <span class="n">model</span><span class="p">(</span><span class="n">batch</span><span class="o">.</span><span class="n">to</span><span class="p">(</span><span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">))</span>
        <span class="n">loss</span> <span class="o">=</span> <span class="n">out</span><span class="o">.</span><span class="n">square</span><span class="p">()</span><span class="o">.</span><span class="n">mean</span><span class="p">()</span>
        <span class="n">loss</span><span class="o">.</span><span class="n">backward</span><span class="p">()</span>
        <span class="k">if</span> <span class="n">device</span><span class="o">.</span><span class="n">type</span> <span class="o">==</span> <span class="s2">&quot;cuda&quot;</span><span class="p">:</span>
            <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">synchronize</span><span class="p">()</span>
    <span class="k">except</span> <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">OutOfMemoryError</span><span class="p">:</span>
        <span class="k">return</span> <span class="p">{</span><span class="s2">&quot;outcome&quot;</span><span class="p">:</span> <span class="s2">&quot;oom&quot;</span><span class="p">},</span> <span class="kc">None</span>
    <span class="k">except</span> <span class="ne">Exception</span> <span class="k">as</span> <span class="n">exc</span><span class="p">:</span>  <span class="c1"># recorded, not hidden: the outcome is the measurement</span>
        <span class="k">return</span> <span class="p">{</span><span class="s2">&quot;outcome&quot;</span><span class="p">:</span> <span class="s2">&quot;error&quot;</span><span class="p">,</span> <span class="s2">&quot;error&quot;</span><span class="p">:</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="nb">type</span><span class="p">(</span><span class="n">exc</span><span class="p">)</span><span class="o">.</span><span class="vm">__name__</span><span class="si">}</span><span class="s2">: </span><span class="si">{</span><span class="n">exc</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">[:</span><span class="mi">300</span><span class="p">]},</span> <span class="kc">None</span>
    <span class="n">elapsed</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">perf_counter</span><span class="p">()</span> <span class="o">-</span> <span class="n">start</span>
    <span class="n">grads</span> <span class="o">=</span> <span class="p">[</span><span class="n">prm</span><span class="o">.</span><span class="n">grad</span> <span class="k">for</span> <span class="n">prm</span> <span class="ow">in</span> <span class="n">model</span><span class="o">.</span><span class="n">parameters</span><span class="p">()</span> <span class="k">if</span> <span class="n">prm</span><span class="o">.</span><span class="n">grad</span> <span class="ow">is</span> <span class="ow">not</span> <span class="kc">None</span><span class="p">]</span>
    <span class="n">finite</span> <span class="o">=</span> <span class="nb">all</span><span class="p">(</span><span class="n">torch</span><span class="o">.</span><span class="n">isfinite</span><span class="p">(</span><span class="n">g</span><span class="p">)</span><span class="o">.</span><span class="n">all</span><span class="p">()</span><span class="o">.</span><span class="n">item</span><span class="p">()</span> <span class="k">for</span> <span class="n">g</span> <span class="ow">in</span> <span class="n">grads</span><span class="p">)</span> <span class="ow">and</span> <span class="n">torch</span><span class="o">.</span><span class="n">isfinite</span><span class="p">(</span><span class="n">loss</span><span class="p">)</span><span class="o">.</span><span class="n">item</span><span class="p">()</span>
    <span class="n">record</span> <span class="o">=</span> <span class="p">{</span>
        <span class="s2">&quot;outcome&quot;</span><span class="p">:</span> <span class="s2">&quot;ok&quot;</span> <span class="k">if</span> <span class="n">finite</span> <span class="k">else</span> <span class="s2">&quot;nan&quot;</span><span class="p">,</span>
        <span class="s2">&quot;seconds&quot;</span><span class="p">:</span> <span class="n">elapsed</span><span class="p">,</span>
        <span class="s2">&quot;peak_bytes&quot;</span><span class="p">:</span> <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">max_memory_allocated</span><span class="p">()</span> <span class="k">if</span> <span class="n">device</span><span class="o">.</span><span class="n">type</span> <span class="o">==</span> <span class="s2">&quot;cuda&quot;</span> <span class="k">else</span> <span class="kc">None</span><span class="p">,</span>
    <span class="p">}</span>
    <span class="n">bimap_grad</span> <span class="o">=</span> <span class="nb">next</span><span class="p">(</span><span class="n">model</span><span class="o">.</span><span class="n">bimap</span><span class="o">.</span><span class="n">parameters</span><span class="p">())</span><span class="o">.</span><span class="n">grad</span>
    <span class="k">return</span> <span class="n">record</span><span class="p">,</span> <span class="p">(</span><span class="kc">None</span> <span class="k">if</span> <span class="n">bimap_grad</span> <span class="ow">is</span> <span class="kc">None</span> <span class="k">else</span> <span class="n">bimap_grad</span><span class="o">.</span><span class="n">detach</span><span class="p">()</span><span class="o">.</span><span class="n">cpu</span><span class="p">()</span><span class="o">.</span><span class="n">double</span><span class="p">())</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">parser</span> <span class="o">=</span> <span class="n">argparse</span><span class="o">.</span><span class="n">ArgumentParser</span><span class="p">(</span><span class="s2">&quot;Manual against automatic backward at the sizes of the real datasets.&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--datasets&quot;</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;hdm05&quot;</span><span class="p">,</span> <span class="s2">&quot;hyperleaf&quot;</span><span class="p">])</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--data-root&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">None</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--means&quot;</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="n">MEANS</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--widths&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="mf">1.0</span><span class="p">,</span> <span class="mf">0.5</span><span class="p">],</span>
                        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;BiMap output size as a fraction of p.&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--dtypes&quot;</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;float64&quot;</span><span class="p">,</span> <span class="s2">&quot;float32&quot;</span><span class="p">])</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--batch-size&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">32</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-batches&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">10</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--device&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;cuda&quot;</span> <span class="k">if</span> <span class="n">torch</span><span class="o">.</span><span class="n">cuda</span><span class="o">.</span><span class="n">is_available</span><span class="p">()</span> <span class="k">else</span> <span class="s2">&quot;cpu&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--storage_path&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;outputs/real_backward&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--seed&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">42</span><span class="p">)</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>
    <span class="n">os</span><span class="o">.</span><span class="n">makedirs</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="n">exist_ok</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">device</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">device</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">device</span><span class="p">)</span>
    <span class="n">rows</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="n">out</span> <span class="o">=</span> <span class="nb">open</span><span class="p">(</span><span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="s2">&quot;passes.jsonl&quot;</span><span class="p">),</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span>
    <span class="k">for</span> <span class="n">name</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">datasets</span><span class="p">:</span>
        <span class="k">try</span><span class="p">:</span>
            <span class="n">data</span> <span class="o">=</span> <span class="n">load</span><span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">data_root</span><span class="p">)</span>
        <span class="k">except</span> <span class="ne">Exception</span> <span class="k">as</span> <span class="n">exc</span><span class="p">:</span>
            <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">: not loaded (</span><span class="si">{</span><span class="nb">type</span><span class="p">(</span><span class="n">exc</span><span class="p">)</span><span class="o">.</span><span class="vm">__name__</span><span class="si">}</span><span class="s2">: </span><span class="si">{</span><span class="n">exc</span><span class="si">}</span><span class="s2">)&quot;</span><span class="p">,</span> <span class="n">flush</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
            <span class="n">traceback</span><span class="o">.</span><span class="n">print_exc</span><span class="p">()</span>
            <span class="k">continue</span>
        <span class="n">n</span><span class="p">,</span> <span class="n">p</span> <span class="o">=</span> <span class="n">data</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="n">data</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span>
        <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">: </span><span class="si">{</span><span class="n">n</span><span class="si">}</span><span class="s2"> matrices </span><span class="si">{</span><span class="n">p</span><span class="si">}</span><span class="s2">x</span><span class="si">{</span><span class="n">p</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">flush</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
        <span class="n">rng</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">random</span><span class="o">.</span><span class="n">default_rng</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">)</span>
        <span class="n">batches</span> <span class="o">=</span> <span class="p">[</span><span class="n">data</span><span class="p">[</span><span class="n">rng</span><span class="o">.</span><span class="n">choice</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">batch_size</span><span class="p">,</span> <span class="n">replace</span><span class="o">=</span><span class="kc">False</span><span class="p">)]</span> <span class="k">for</span> <span class="n">_</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">n_batches</span><span class="p">)]</span>
        <span class="k">for</span> <span class="n">dtype_name</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">dtypes</span><span class="p">:</span>
            <span class="n">dtype</span> <span class="o">=</span> <span class="nb">getattr</span><span class="p">(</span><span class="n">torch</span><span class="p">,</span> <span class="n">dtype_name</span><span class="p">)</span>
            <span class="k">for</span> <span class="n">width</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">widths</span><span class="p">:</span>
                <span class="n">h</span> <span class="o">=</span> <span class="nb">max</span><span class="p">(</span><span class="mi">2</span><span class="p">,</span> <span class="nb">int</span><span class="p">(</span><span class="nb">round</span><span class="p">(</span><span class="n">width</span> <span class="o">*</span> <span class="n">p</span><span class="p">)))</span>
                <span class="k">for</span> <span class="n">mean</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">:</span>
                    <span class="k">for</span> <span class="n">b</span><span class="p">,</span> <span class="n">batch</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">batches</span><span class="p">):</span>
                        <span class="n">grads</span> <span class="o">=</span> <span class="p">{}</span>
                        <span class="k">for</span> <span class="n">autograd</span> <span class="ow">in</span> <span class="p">(</span><span class="kc">False</span><span class="p">,</span> <span class="kc">True</span><span class="p">):</span>
                            <span class="n">record</span><span class="p">,</span> <span class="n">grad</span> <span class="o">=</span> <span class="n">one_pass</span><span class="p">(</span><span class="n">batch</span><span class="p">,</span> <span class="n">p</span><span class="p">,</span> <span class="n">h</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">autograd</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">seed</span> <span class="o">+</span> <span class="n">b</span><span class="p">)</span>
                            <span class="n">grads</span><span class="p">[</span><span class="n">autograd</span><span class="p">]</span> <span class="o">=</span> <span class="n">grad</span>
                            <span class="n">record</span><span class="o">.</span><span class="n">update</span><span class="p">(</span><span class="n">dataset</span><span class="o">=</span><span class="n">name</span><span class="p">,</span> <span class="n">p</span><span class="o">=</span><span class="n">p</span><span class="p">,</span> <span class="n">h</span><span class="o">=</span><span class="n">h</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype_name</span><span class="p">,</span> <span class="n">mean</span><span class="o">=</span><span class="n">mean</span><span class="p">,</span>
                                          <span class="n">path</span><span class="o">=</span><span class="s2">&quot;autograd&quot;</span> <span class="k">if</span> <span class="n">autograd</span> <span class="k">else</span> <span class="s2">&quot;manual&quot;</span><span class="p">,</span> <span class="n">batch</span><span class="o">=</span><span class="n">b</span><span class="p">)</span>
                            <span class="n">rows</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">record</span><span class="p">)</span>
                        <span class="k">if</span> <span class="n">grads</span><span class="p">[</span><span class="kc">False</span><span class="p">]</span> <span class="ow">is</span> <span class="ow">not</span> <span class="kc">None</span> <span class="ow">and</span> <span class="n">grads</span><span class="p">[</span><span class="kc">True</span><span class="p">]</span> <span class="ow">is</span> <span class="ow">not</span> <span class="kc">None</span> <span class="ow">and</span> <span class="n">rows</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">][</span><span class="s2">&quot;outcome&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="n">rows</span><span class="p">[</span><span class="o">-</span><span class="mi">2</span><span class="p">][</span><span class="s2">&quot;outcome&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="s2">&quot;ok&quot;</span><span class="p">:</span>
                            <span class="n">diff</span> <span class="o">=</span> <span class="p">(</span><span class="n">grads</span><span class="p">[</span><span class="kc">True</span><span class="p">]</span> <span class="o">-</span> <span class="n">grads</span><span class="p">[</span><span class="kc">False</span><span class="p">])</span><span class="o">.</span><span class="n">norm</span><span class="p">()</span> <span class="o">/</span> <span class="n">grads</span><span class="p">[</span><span class="kc">False</span><span class="p">]</span><span class="o">.</span><span class="n">norm</span><span class="p">()</span><span class="o">.</span><span class="n">clamp_min</span><span class="p">(</span><span class="mf">1e-300</span><span class="p">)</span>
                            <span class="n">rows</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">][</span><span class="s2">&quot;rel_grad_diff&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">rows</span><span class="p">[</span><span class="o">-</span><span class="mi">2</span><span class="p">][</span><span class="s2">&quot;rel_grad_diff&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="nb">float</span><span class="p">(</span><span class="n">diff</span><span class="p">)</span>
                        <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">[</span><span class="o">-</span><span class="mi">2</span><span class="p">:]:</span>
                            <span class="n">out</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="n">json</span><span class="o">.</span><span class="n">dumps</span><span class="p">(</span><span class="n">r</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
                        <span class="n">out</span><span class="o">.</span><span class="n">flush</span><span class="p">()</span>
                    <span class="n">summary</span> <span class="o">=</span> <span class="p">{}</span>
                    <span class="k">for</span> <span class="n">path</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;manual&quot;</span><span class="p">,</span> <span class="s2">&quot;autograd&quot;</span><span class="p">):</span>
                        <span class="n">sel</span> <span class="o">=</span> <span class="p">[</span><span class="n">r</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span> <span class="k">if</span> <span class="p">(</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;dataset&quot;</span><span class="p">],</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;dtype&quot;</span><span class="p">],</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;h&quot;</span><span class="p">],</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;mean&quot;</span><span class="p">],</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;path&quot;</span><span class="p">])</span> <span class="o">==</span> <span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">dtype_name</span><span class="p">,</span> <span class="n">h</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">path</span><span class="p">)]</span>
                        <span class="n">counts</span> <span class="o">=</span> <span class="p">{</span><span class="n">k</span><span class="p">:</span> <span class="nb">sum</span><span class="p">(</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;outcome&quot;</span><span class="p">]</span> <span class="o">==</span> <span class="n">k</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">sel</span><span class="p">)</span> <span class="k">for</span> <span class="n">k</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;ok&quot;</span><span class="p">,</span> <span class="s2">&quot;nan&quot;</span><span class="p">,</span> <span class="s2">&quot;oom&quot;</span><span class="p">,</span> <span class="s2">&quot;error&quot;</span><span class="p">)}</span>
                        <span class="n">peaks</span> <span class="o">=</span> <span class="p">[</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;peak_bytes&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">sel</span> <span class="k">if</span> <span class="n">r</span><span class="o">.</span><span class="n">get</span><span class="p">(</span><span class="s2">&quot;peak_bytes&quot;</span><span class="p">)]</span>
                        <span class="n">summary</span><span class="p">[</span><span class="n">path</span><span class="p">]</span> <span class="o">=</span> <span class="p">(</span><span class="n">counts</span><span class="p">,</span> <span class="nb">max</span><span class="p">(</span><span class="n">peaks</span><span class="p">)</span> <span class="o">/</span> <span class="mi">2</span><span class="o">**</span><span class="mi">20</span> <span class="k">if</span> <span class="n">peaks</span> <span class="k">else</span> <span class="nb">float</span><span class="p">(</span><span class="s2">&quot;nan&quot;</span><span class="p">))</span>
                    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  </span><span class="si">{</span><span class="n">dtype_name</span><span class="si">:</span><span class="s2">8s</span><span class="si">}</span><span class="s2"> h=</span><span class="si">{</span><span class="n">h</span><span class="si">:</span><span class="s2">4d</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">mean</span><span class="si">:</span><span class="s2">32s</span><span class="si">}</span><span class="s2"> manuel </span><span class="si">{</span><span class="n">summary</span><span class="p">[</span><span class="s1">&#39;manual&#39;</span><span class="p">][</span><span class="mi">0</span><span class="p">]</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">summary</span><span class="p">[</span><span class="s1">&#39;manual&#39;</span><span class="p">][</span><span class="mi">1</span><span class="p">]</span><span class="si">:</span><span class="s2">9.1f</span><span class="si">}</span><span class="s2"> Mo&quot;</span>
                          <span class="sa">f</span><span class="s2">&quot; | auto </span><span class="si">{</span><span class="n">summary</span><span class="p">[</span><span class="s1">&#39;autograd&#39;</span><span class="p">][</span><span class="mi">0</span><span class="p">]</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">summary</span><span class="p">[</span><span class="s1">&#39;autograd&#39;</span><span class="p">][</span><span class="mi">1</span><span class="p">]</span><span class="si">:</span><span class="s2">9.1f</span><span class="si">}</span><span class="s2"> Mo&quot;</span><span class="p">,</span> <span class="n">flush</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">out</span><span class="o">.</span><span class="n">close</span><span class="p">()</span>
</pre></div>

</div>
</details>

## Parameters

<div class="params">
<div class="param">
<div class="param-head">
<span class="param-flag">--datasets</span><span class="param-default">default <b>[&#x27;hdm05&#x27;, &#x27;hyperleaf&#x27;]</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--data-root</span><span class="param-type">str</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--means</span><span class="param-default">default <b>MEANS</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--widths</span><span class="param-type">float</span><span class="param-default">default <b>[1.0, 0.5]</b></span>
</div>
<p class="param-help">BiMap output size as a fraction of p.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--dtypes</span><span class="param-default">default <b>[&#x27;float64&#x27;, &#x27;float32&#x27;]</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--batch-size</span><span class="param-type">int</span><span class="param-default">default <b>32</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-batches</span><span class="param-type">int</span><span class="param-default">default <b>10</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--device</span><span class="param-type">str</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--storage_path</span><span class="param-type">str</span><span class="param-default">default <b>outputs/real_backward</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--seed</span><span class="param-type">int</span><span class="param-default">default <b>42</b></span>
</div>

</div>
</div>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_real_backward.json" data-title="spdnet_real_backward"></div>
<details class="exp-params" open>
<summary>commands · spdnet_real_backward (1)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/batchnorm_cost/real_backward.py --device cuda</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">hdm05: 19491 matrices 93x93
  float64  h=  93 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      56.2 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      67.3 Mo
  float64  h=  93 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      60.4 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      73.6 Mo
  float64  h=  93 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      61.4 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      75.1 Mo
  float64  h=  93 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      60.0 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      73.3 Mo
  float64  h=  93 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      72.1 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     111.0 Mo
  float64  h=  93 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     125.1 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     151.6 Mo
  float64  h=  46 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      38.8 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      38.4 Mo
  float64  h=  46 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      35.1 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      40.4 Mo
  float64  h=  46 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      35.7 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      40.9 Mo
  float64  h=  46 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      34.9 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      40.2 Mo
  float64  h=  46 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      38.3 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      49.9 Mo
  float64  h=  46 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      51.0 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      59.7 Mo
  float32  h=  93 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      31.4 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      36.5 Mo
  float32  h=  93 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      31.7 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      38.1 Mo
  float32  h=  93 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      32.7 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      39.1 Mo
  float32  h=  93 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      31.5 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      38.0 Mo
  float32  h=  93 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      37.6 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      57.2 Mo
  float32  h=  93 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     122.7 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     146.8 Mo
  float32  h=  46 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      20.9 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      23.1 Mo
  float32  h=  46 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      19.2 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      21.8 Mo
  float32  h=  46 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      19.7 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      22.3 Mo
  float32  h=  46 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      19.1 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      21.7 Mo
  float32  h=  46 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      20.8 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      26.7 Mo
  float32  h=  46 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      49.8 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      56.8 Mo
hyperleaf: 1590 matrices 204x204
  float64  h= 204 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     163.4 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     212.6 Mo
  float64  h= 204 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     182.5 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     242.2 Mo
  float64  h= 204 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     193.3 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     255.0 Mo
  float64  h= 204 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     180.6 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     240.4 Mo
  float64  h= 204 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     238.7 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     425.1 Mo
  float64  h= 204 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     651.8 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     764.9 Mo
  float64  h= 102 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     101.7 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     123.8 Mo
  float64  h= 102 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      86.6 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     111.3 Mo
  float64  h= 102 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      91.3 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     116.5 Mo
  float64  h= 102 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      91.8 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     116.6 Mo
  float64  h= 102 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     102.3 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     158.7 Mo
  float64  h= 102 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     166.7 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     207.0 Mo
  float32  h= 204 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     100.9 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     125.5 Mo
  float32  h= 204 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      99.8 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     129.7 Mo
  float32  h= 204 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     105.3 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     136.1 Mo
  float32  h= 204 log_euclidean                    manuel {&#x27;ok&#x27;: 6, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 4}     104.3 Mo | auto {&#x27;ok&#x27;: 6, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 4}     136.1 Mo
  float32  h= 204 affine_invariant                 manuel {&#x27;ok&#x27;: 6, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 4}     127.0 Mo | auto {&#x27;ok&#x27;: 6, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 4}     220.2 Mo
  float32  h= 204 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     638.3 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     746.2 Mo
  float32  h= 102 arithmetic                       manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      58.9 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      70.0 Mo
  float32  h= 102 harmonic                         manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      60.7 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      73.0 Mo
  float32  h= 102 geometric_arithmetic_harmonic    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      55.0 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      67.6 Mo
  float32  h= 102 log_euclidean                    manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      56.1 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      68.5 Mo
  float32  h= 102 affine_invariant                 manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      60.5 Mo | auto {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}      88.7 Mo
  float32  h= 102 bures_wasserstein                manuel {&#x27;ok&#x27;: 10, &#x27;nan&#x27;: 0, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     161.8 Mo | auto {&#x27;ok&#x27;: 0, &#x27;nan&#x27;: 10, &#x27;oom&#x27;: 0, &#x27;error&#x27;: 0}     195.0 Mo
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.29ms
Installed 1 package in 2ms
4-deeplearning/batchnorm_cost/real_backward.py:53: AutogradOnlyWarning: use_autograd=False: yetanotherspdnet.nn.BiMap(parametrization_mode=&#x27;static&#x27;) has no manual backward and is differentiated by autograd (the static Stiefel parametrization is torch.nn.utils.parametrizations.orthogonal (Householder product / matrix exponential, differentiated by autograd; no eigenvalue gap appears in its backward). parametrization_mode=&#x27;dynamic&#x27; uses the manual QR / polar retractions.) See yetanotherspdnet.functions.dispatch.AUTOGRAD_ONLY.
  self.bimap = BiMap(p, h, use_autograd=autograd, device=device, dtype=dtype, generator=generator)
.venv/lib/python3.12/site-packages/spdnet_datasets/core/config.py:50: UserWarning: SPDNET_DATA_ROOT is not set: the datasets are looked for under ~/spdnet_data. Set SPDNET_DATA_ROOT, or pass data_dir=, to use another copy.
  return get_data_root() / domain / name
4-deeplearning/batchnorm_cost/real_backward.py:46: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  return torch.as_tensor(np.asarray(bunch.covariances))
</div>
</details>
</div>

## Config

`4-deeplearning/experiments/spdnet_real_backward.yaml`

<a class="back-link" href="../../chapters/4-deeplearning/">← All experiments in 4 · Deep Learning</a>
