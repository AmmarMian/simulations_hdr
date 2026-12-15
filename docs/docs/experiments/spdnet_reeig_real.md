<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/4-deeplearning/">4 · Deep Learning</a>
<span class="sep">/</span>
<span class="here">spdnet_reeig_real</span>
</nav>

# spdnet_reeig_real

ReEig threshold against the spectra of HDM05 and HyperLeaf, and the Loewner factor of LogEig it caps

**Tags:** `deeplearning`  `spdnet`  `reeig`

## Run

```sh
uv run python 4-deeplearning/reeig_spectrum/real_data.py
```

<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/4-deeplearning/reeig_spectrum/real_data.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">276 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">4-deeplearning/reeig_spectrum/real_data.py</p>
<div class="highlight"><pre><span></span><span class="c1"># The same two measurements as main.py, on the datasets of the chapter.</span>
<span class="c1">#</span>
<span class="c1"># main.py establishes the mechanism on simulated CovPool matrices: the largest</span>
<span class="c1"># entry of the Loewner matrix of prop:spdnet-diffm for LogEig is 1/lambda_min,</span>
<span class="c1"># and a ReEig layer of threshold eps caps it at 1/eps. What that costs and buys</span>
<span class="c1"># on real data depends on the spectrum of the real data, which is what this</span>
<span class="c1"># script measures.</span>
<span class="c1">#</span>
<span class="c1"># It cannot be run here — the datasets are not distributable and were not</span>
<span class="c1"># available on the machine this was written on — so it is written to be run</span>
<span class="c1"># elsewhere, on a machine that has them, with --device cuda. Run --self-test</span>
<span class="c1"># first: it exercises every code path on synthetic matrices and needs no data.</span>
<span class="c1">#</span>
<span class="c1"># Note on the ReEig threshold. eps is an *absolute* floor on the eigenvalues,</span>
<span class="c1"># so it is not scale free: the dataset configurations of sigpro_2026 apply a</span>
<span class="c1"># scaling_factor (190.0 for HDM05), and multiplying the matrices by a constant</span>
<span class="c1"># multiplies the spectrum by it while leaving eps where it is. The digest below</span>
<span class="c1"># therefore reports the spectrum&#39;s own scale next to the threshold, so that a</span>
<span class="c1"># fraction of clamped eigenvalues can be read for what it is.</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">argparse</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">os</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">matplotlib.pyplot</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">plt</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">torch</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.exporter</span><span class="w"> </span><span class="kn">import</span> <span class="n">save_tikz</span><span class="p">,</span> <span class="n">write_prov_sidecar</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.plot_style</span><span class="w"> </span><span class="kn">import</span> <span class="n">apply_style</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">common</span><span class="w"> </span><span class="kn">import</span> <span class="n">decaying_covariance</span><span class="p">,</span> <span class="n">resolve_device</span><span class="p">,</span> <span class="n">sample_covpool</span><span class="p">,</span> <span class="n">spectral_summary</span>

<span class="c1"># Sizes announced in the chapter, used only to check what is loaded against</span>
<span class="c1"># what is expected and to warn on a mismatch.</span>
<span class="n">EXPECTED</span> <span class="o">=</span> <span class="p">{</span>
    <span class="s2">&quot;hdm05&quot;</span><span class="p">:</span> <span class="p">{</span><span class="s2">&quot;n_features&quot;</span><span class="p">:</span> <span class="mi">93</span><span class="p">,</span> <span class="s2">&quot;condition&quot;</span><span class="p">:</span> <span class="mf">9.1e5</span><span class="p">},</span>
    <span class="s2">&quot;hyperleaf&quot;</span><span class="p">:</span> <span class="p">{</span><span class="s2">&quot;n_features&quot;</span><span class="p">:</span> <span class="mi">204</span><span class="p">,</span> <span class="s2">&quot;condition&quot;</span><span class="p">:</span> <span class="mf">6.0e6</span><span class="p">},</span>
<span class="p">}</span>
<span class="c1"># Rices90 was dropped from the chapter on 2026-12-14.</span>


<span class="k">def</span><span class="w"> </span><span class="nf">load_covariances</span><span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">path</span><span class="p">,</span> <span class="n">max_samples</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="o">**</span><span class="n">kwargs</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Stack a dataset&#39;s SPD matrices into one tensor, through spdnet_datasets.</span>

<span class="sd">    The fetch_&lt;name&gt;() functions of spdnet-datasets (main) download or read the</span>
<span class="sd">    data and cache the covariances: HDM05 from the ETH SPDNet matrices</span>
<span class="sd">    (source=&quot;eth&quot;, 603 MB, direct download), HyperLeaf2024 from the Kaggle</span>
<span class="sd">    competition (needs a Kaggle token and the rules accepted). ``path`` is the</span>
<span class="sd">    read-only data root ($SPDNET_DATA_ROOT) or None for the library default.</span>
<span class="sd">    &quot;&quot;&quot;</span>
    <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;hdm05&quot;</span><span class="p">:</span>
        <span class="kn">from</span><span class="w"> </span><span class="nn">spdnet_datasets.skeleton.hdm05</span><span class="w"> </span><span class="kn">import</span> <span class="n">fetch_hdm05</span>
        <span class="n">bunch</span> <span class="o">=</span> <span class="n">fetch_hdm05</span><span class="p">(</span><span class="n">data_dir</span><span class="o">=</span><span class="n">path</span><span class="p">,</span> <span class="n">source</span><span class="o">=</span><span class="s2">&quot;eth&quot;</span><span class="p">,</span> <span class="o">**</span><span class="n">kwargs</span><span class="p">)</span>
    <span class="k">elif</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;hyperleaf&quot;</span><span class="p">:</span>
        <span class="kn">from</span><span class="w"> </span><span class="nn">spdnet_datasets.hyperspectral.hyperleaf</span><span class="w"> </span><span class="kn">import</span> <span class="n">fetch_hyperleaf</span>
        <span class="n">bunch</span> <span class="o">=</span> <span class="n">fetch_hyperleaf</span><span class="p">(</span><span class="n">data_dir</span><span class="o">=</span><span class="n">path</span><span class="p">,</span> <span class="o">**</span><span class="n">kwargs</span><span class="p">)</span>
    <span class="k">else</span><span class="p">:</span>
        <span class="k">raise</span> <span class="ne">ValueError</span><span class="p">(</span><span class="n">name</span><span class="p">)</span>
    <span class="n">covariances</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">as_tensor</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">asarray</span><span class="p">(</span><span class="n">bunch</span><span class="o">.</span><span class="n">covariances</span><span class="p">))</span>
    <span class="k">if</span> <span class="n">max_samples</span> <span class="ow">is</span> <span class="ow">not</span> <span class="kc">None</span> <span class="ow">and</span> <span class="n">covariances</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span> <span class="o">&gt;</span> <span class="n">max_samples</span><span class="p">:</span>
        <span class="n">keep</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linspace</span><span class="p">(</span><span class="mi">0</span><span class="p">,</span> <span class="n">covariances</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span> <span class="o">-</span> <span class="mi">1</span><span class="p">,</span> <span class="n">max_samples</span><span class="p">)</span><span class="o">.</span><span class="n">round</span><span class="p">()</span><span class="o">.</span><span class="n">astype</span><span class="p">(</span><span class="nb">int</span><span class="p">)</span>
        <span class="n">covariances</span> <span class="o">=</span> <span class="n">covariances</span><span class="p">[</span><span class="n">keep</span><span class="p">]</span>
    <span class="k">return</span> <span class="n">covariances</span><span class="o">.</span><span class="n">to</span><span class="p">(</span><span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">synthetic_covariances</span><span class="p">(</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="mi">0</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Stand-in for --self-test: CovPool matrices in the regime of the chapter.&quot;&quot;&quot;</span>
    <span class="n">generator</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">Generator</span><span class="p">(</span><span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">)</span>
    <span class="n">generator</span><span class="o">.</span><span class="n">manual_seed</span><span class="p">(</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">true_covariance</span> <span class="o">=</span> <span class="n">decaying_covariance</span><span class="p">(</span><span class="mi">64</span><span class="p">,</span> <span class="mf">1e6</span><span class="p">,</span> <span class="n">device</span><span class="o">=</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">dtype</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">sample_covpool</span><span class="p">(</span><span class="n">true_covariance</span><span class="p">,</span> <span class="mi">192</span><span class="p">,</span> <span class="mi">64</span><span class="p">,</span> <span class="n">generator</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">median</span><span class="p">(</span><span class="n">values</span><span class="p">):</span>
    <span class="k">return</span> <span class="nb">float</span><span class="p">(</span><span class="n">torch</span><span class="o">.</span><span class="n">median</span><span class="p">(</span><span class="n">values</span><span class="p">)</span><span class="o">.</span><span class="n">cpu</span><span class="p">())</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">parser</span> <span class="o">=</span> <span class="n">argparse</span><span class="o">.</span><span class="n">ArgumentParser</span><span class="p">(</span>
        <span class="s2">&quot;Effect of the ReEig threshold on the spectra of the real datasets of &quot;</span>
        <span class="s2">&quot;the chapter, and on the Loewner factor of the backward pass.&quot;</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--dataset&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;hdm05&quot;</span><span class="p">,</span> <span class="n">choices</span><span class="o">=</span><span class="nb">sorted</span><span class="p">(</span><span class="n">EXPECTED</span><span class="p">),</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Which dataset of the chapter to measure.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--data-root&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">None</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Read-only copy of the dataset; default: spdnet-datasets fetches it &quot;</span>
             <span class="s2">&quot;into its cache ($SPDNET_CACHE_DIR).&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--scaling-factor&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">None</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Passed through to the loader. The sigpro_2026 config uses 190.0 &quot;</span>
             <span class="s2">&quot;for HDM05; leaving this unset uses the loader&#39;s own default.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--max-samples&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">None</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Cap on the number of matrices read, for a quick pass.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--eps-values&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span>
        <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="mf">1e-6</span><span class="p">,</span> <span class="mf">1e-5</span><span class="p">,</span> <span class="mf">1e-4</span><span class="p">,</span> <span class="mf">1e-3</span><span class="p">,</span> <span class="mf">1e-2</span><span class="p">,</span> <span class="mf">1e-1</span><span class="p">],</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;ReEig thresholds to sweep. The layer&#39;s default is 1e-4.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--self-test&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="s2">&quot;store_true&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Run on synthetic matrices instead of the dataset, to check that &quot;</span>
             <span class="s2">&quot;the script works before pointing it at data.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span>
        <span class="s2">&quot;--storage_path&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;outputs/reeig_real&quot;</span><span class="p">,</span>
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Output directory for LaTeX exports.&quot;</span><span class="p">,</span>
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
        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Compute device: cpu or cuda. MPS is refused, see common.py.&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--seed&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">42</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Base seed.&quot;</span><span class="p">)</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">show_interactive</span><span class="p">:</span>
        <span class="n">apply_style</span><span class="p">()</span>

    <span class="n">os</span><span class="o">.</span><span class="n">makedirs</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="n">exist_ok</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>

    <span class="n">device</span> <span class="o">=</span> <span class="n">resolve_device</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">device</span><span class="p">)</span>
    <span class="n">dtype</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">float64</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">self_test</span><span class="p">:</span>
        <span class="n">covariances</span> <span class="o">=</span> <span class="n">synthetic_covariances</span><span class="p">(</span><span class="n">device</span><span class="p">,</span> <span class="n">dtype</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">seed</span><span class="p">)</span>
        <span class="n">label</span> <span class="o">=</span> <span class="s2">&quot;synthétique (auto-test)&quot;</span>
    <span class="k">else</span><span class="p">:</span>
        <span class="n">covariances</span> <span class="o">=</span> <span class="n">load_covariances</span><span class="p">(</span>
            <span class="n">args</span><span class="o">.</span><span class="n">dataset</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">data_root</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">max_samples</span><span class="p">,</span> <span class="n">device</span><span class="p">,</span> <span class="n">dtype</span>
        <span class="p">)</span>
        <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">scaling_factor</span> <span class="ow">is</span> <span class="ow">not</span> <span class="kc">None</span><span class="p">:</span>
            <span class="n">covariances</span> <span class="o">=</span> <span class="n">covariances</span> <span class="o">*</span> <span class="n">args</span><span class="o">.</span><span class="n">scaling_factor</span>
        <span class="n">label</span> <span class="o">=</span> <span class="n">args</span><span class="o">.</span><span class="n">dataset</span>

    <span class="n">n_matrices</span><span class="p">,</span> <span class="n">n_features</span> <span class="o">=</span> <span class="n">covariances</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="n">covariances</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">label</span><span class="si">}</span><span class="s2">: </span><span class="si">{</span><span class="n">n_matrices</span><span class="si">}</span><span class="s2"> matrices de taille </span><span class="si">{</span><span class="n">n_features</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="k">if</span> <span class="ow">not</span> <span class="n">args</span><span class="o">.</span><span class="n">self_test</span><span class="p">:</span>
        <span class="n">expected</span> <span class="o">=</span> <span class="n">EXPECTED</span><span class="p">[</span><span class="n">args</span><span class="o">.</span><span class="n">dataset</span><span class="p">][</span><span class="s2">&quot;n_features&quot;</span><span class="p">]</span>
        <span class="k">if</span> <span class="n">n_features</span> <span class="o">!=</span> <span class="n">expected</span><span class="p">:</span>
            <span class="nb">print</span><span class="p">(</span>
                <span class="sa">f</span><span class="s2">&quot;  ATTENTION: le chapitre annonce des matrices </span><span class="si">{</span><span class="n">expected</span><span class="si">}</span><span class="s2">x</span><span class="si">{</span><span class="n">expected</span><span class="si">}</span><span class="s2"> &quot;</span>
                <span class="sa">f</span><span class="s2">&quot;pour </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">dataset</span><span class="si">}</span><span class="s2">, celles-ci sont </span><span class="si">{</span><span class="n">n_features</span><span class="si">}</span><span class="s2">x</span><span class="si">{</span><span class="n">n_features</span><span class="si">}</span><span class="s2">.&quot;</span>
            <span class="p">)</span>

    <span class="c1"># The spectrum is computed once; the eps sweep only re-reads it. Doing it</span>
    <span class="c1"># inside the loop would re-run an eigendecomposition per threshold for</span>
    <span class="c1"># nothing, which on Rices90-sized data is the whole runtime.</span>
    <span class="n">eigenvalues</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">eigvalsh</span><span class="p">(</span><span class="n">covariances</span><span class="p">)</span>
    <span class="n">lambda_min</span> <span class="o">=</span> <span class="n">eigenvalues</span><span class="o">.</span><span class="n">min</span><span class="p">(</span><span class="n">dim</span><span class="o">=-</span><span class="mi">1</span><span class="p">)</span><span class="o">.</span><span class="n">values</span>
    <span class="n">lambda_max</span> <span class="o">=</span> <span class="n">eigenvalues</span><span class="o">.</span><span class="n">max</span><span class="p">(</span><span class="n">dim</span><span class="o">=-</span><span class="mi">1</span><span class="p">)</span><span class="o">.</span><span class="n">values</span>
    <span class="n">condition</span> <span class="o">=</span> <span class="n">lambda_max</span> <span class="o">/</span> <span class="n">lambda_min</span>

    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  lambda_max median  : </span><span class="si">{</span><span class="n">median</span><span class="p">(</span><span class="n">lambda_max</span><span class="p">)</span><span class="si">:</span><span class="s2">.3e</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  lambda_min median  : </span><span class="si">{</span><span class="n">median</span><span class="p">(</span><span class="n">lambda_min</span><span class="p">)</span><span class="si">:</span><span class="s2">.3e</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  conditionnement    : </span><span class="si">{</span><span class="n">median</span><span class="p">(</span><span class="n">condition</span><span class="p">)</span><span class="si">:</span><span class="s2">.3e</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">end</span><span class="o">=</span><span class="s2">&quot;&quot;</span><span class="p">)</span>
    <span class="k">if</span> <span class="ow">not</span> <span class="n">args</span><span class="o">.</span><span class="n">self_test</span><span class="p">:</span>
        <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;   (chapitre: </span><span class="si">{</span><span class="n">EXPECTED</span><span class="p">[</span><span class="n">args</span><span class="o">.</span><span class="n">dataset</span><span class="p">][</span><span class="s1">&#39;condition&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">.1e</span><span class="si">}</span><span class="s2">)&quot;</span><span class="p">)</span>
    <span class="k">else</span><span class="p">:</span>
        <span class="nb">print</span><span class="p">()</span>

    <span class="n">records</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="nb">print</span><span class="p">()</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="s1">&#39;eps&#39;</span><span class="si">:</span><span class="s2">&gt;9s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;</span><span class="si">% e</span><span class="s1">cretees&#39;</span><span class="si">:</span><span class="s2">&gt;11s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;Loewner&#39;</span><span class="si">:</span><span class="s2">&gt;11s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;+ReEig&#39;</span><span class="si">:</span><span class="s2">&gt;11s</span><span class="si">}</span><span class="s2"> &quot;</span>
          <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="s1">&#39;gain&#39;</span><span class="si">:</span><span class="s2">&gt;9s</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="k">for</span> <span class="n">eps</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">eps_values</span><span class="p">:</span>
        <span class="n">summary</span> <span class="o">=</span> <span class="n">spectral_summary</span><span class="p">(</span><span class="n">covariances</span><span class="p">,</span> <span class="n">eps</span><span class="p">)</span>
        <span class="n">raw</span> <span class="o">=</span> <span class="n">median</span><span class="p">(</span><span class="n">summary</span><span class="p">[</span><span class="s2">&quot;loewner_max&quot;</span><span class="p">])</span>
        <span class="n">rectified</span> <span class="o">=</span> <span class="n">median</span><span class="p">(</span><span class="n">summary</span><span class="p">[</span><span class="s2">&quot;loewner_max_reeig&quot;</span><span class="p">])</span>
        <span class="n">records</span><span class="o">.</span><span class="n">append</span><span class="p">(</span>
            <span class="p">{</span>
                <span class="s2">&quot;eps&quot;</span><span class="p">:</span> <span class="n">eps</span><span class="p">,</span>
                <span class="s2">&quot;fraction&quot;</span><span class="p">:</span> <span class="n">median</span><span class="p">(</span><span class="n">summary</span><span class="p">[</span><span class="s2">&quot;fraction_clamped&quot;</span><span class="p">]),</span>
                <span class="s2">&quot;loewner&quot;</span><span class="p">:</span> <span class="n">raw</span><span class="p">,</span>
                <span class="s2">&quot;loewner_reeig&quot;</span><span class="p">:</span> <span class="n">rectified</span><span class="p">,</span>
            <span class="p">}</span>
        <span class="p">)</span>
        <span class="nb">print</span><span class="p">(</span>
            <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">eps</span><span class="si">:</span><span class="s2">9.0e</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="mi">100</span><span class="w"> </span><span class="o">*</span><span class="w"> </span><span class="n">records</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">][</span><span class="s1">&#39;fraction&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">10.1f</span><span class="si">}</span><span class="s2">% &quot;</span>
            <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">raw</span><span class="si">:</span><span class="s2">11.3e</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">rectified</span><span class="si">:</span><span class="s2">11.3e</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">raw</span><span class="w"> </span><span class="o">/</span><span class="w"> </span><span class="n">rectified</span><span class="si">:</span><span class="s2">8.1f</span><span class="si">}</span><span class="s2">x&quot;</span>
        <span class="p">)</span>

    <span class="n">fig</span><span class="p">,</span> <span class="n">axes</span> <span class="o">=</span> <span class="n">plt</span><span class="o">.</span><span class="n">subplots</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">,</span> <span class="n">figsize</span><span class="o">=</span><span class="p">(</span><span class="mf">3.4</span> <span class="o">*</span> <span class="mi">2</span><span class="p">,</span> <span class="mf">3.4</span><span class="p">))</span>

    <span class="c1"># ---- Panel (a): the spectrum, with every threshold drawn across it -----</span>
    <span class="n">ax</span> <span class="o">=</span> <span class="n">axes</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span>
    <span class="n">index</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">arange</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="n">n_features</span> <span class="o">+</span> <span class="mi">1</span><span class="p">)</span>
    <span class="n">spectra</span> <span class="o">=</span> <span class="n">eigenvalues</span><span class="o">.</span><span class="n">flip</span><span class="p">(</span><span class="o">-</span><span class="mi">1</span><span class="p">)</span><span class="o">.</span><span class="n">cpu</span><span class="p">()</span><span class="o">.</span><span class="n">numpy</span><span class="p">()</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">fill_between</span><span class="p">(</span>
        <span class="n">index</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">quantile</span><span class="p">(</span><span class="n">spectra</span><span class="p">,</span> <span class="mf">0.05</span><span class="p">,</span> <span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">),</span> <span class="n">np</span><span class="o">.</span><span class="n">quantile</span><span class="p">(</span><span class="n">spectra</span><span class="p">,</span> <span class="mf">0.95</span><span class="p">,</span> <span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">),</span>
        <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C0&quot;</span><span class="p">,</span> <span class="n">alpha</span><span class="o">=</span><span class="mf">0.2</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mi">0</span><span class="p">,</span> <span class="n">zorder</span><span class="o">=</span><span class="mi">1</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">plot</span><span class="p">(</span>
        <span class="n">index</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">median</span><span class="p">(</span><span class="n">spectra</span><span class="p">,</span> <span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">),</span> <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C0&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.3</span><span class="p">,</span> <span class="n">zorder</span><span class="o">=</span><span class="mi">3</span><span class="p">,</span>
        <span class="n">label</span><span class="o">=</span><span class="s2">&quot;spectre médian&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="k">for</span> <span class="n">eps</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">eps_values</span><span class="p">:</span>
        <span class="n">ax</span><span class="o">.</span><span class="n">axhline</span><span class="p">(</span><span class="n">eps</span><span class="p">,</span> <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C3&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">0.6</span><span class="p">,</span> <span class="n">linestyle</span><span class="o">=</span><span class="s2">&quot;--&quot;</span><span class="p">,</span> <span class="n">zorder</span><span class="o">=</span><span class="mi">2</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">axhline</span><span class="p">(</span>
        <span class="n">args</span><span class="o">.</span><span class="n">eps_values</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C3&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">0.6</span><span class="p">,</span> <span class="n">linestyle</span><span class="o">=</span><span class="s2">&quot;--&quot;</span><span class="p">,</span>
        <span class="n">label</span><span class="o">=</span><span class="sa">r</span><span class="s2">&quot;seuils $\varepsilon$&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_yscale</span><span class="p">(</span><span class="s2">&quot;log&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_xlabel</span><span class="p">(</span><span class="s2">&quot;rang de la valeur propre&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_ylabel</span><span class="p">(</span><span class="s2">&quot;valeur propre&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_title</span><span class="p">(</span><span class="n">label</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">legend</span><span class="p">()</span>

    <span class="c1"># ---- Panel (b): what the threshold clamps, and what it buys ------------</span>
    <span class="c1"># Two quantities on one panel with twin axes: the fraction of the spectrum</span>
    <span class="c1"># rectified (the price, in bias) against the Loewner factor (what is</span>
    <span class="c1"># bought). Reading them together is the whole point — a threshold that</span>
    <span class="c1"># buys nothing is one that clamps nothing.</span>
    <span class="n">ax</span> <span class="o">=</span> <span class="n">axes</span><span class="p">[</span><span class="mi">1</span><span class="p">]</span>
    <span class="n">eps_values</span> <span class="o">=</span> <span class="p">[</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;eps&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">]</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">plot</span><span class="p">(</span>
        <span class="n">eps_values</span><span class="p">,</span> <span class="p">[</span><span class="mi">100</span> <span class="o">*</span> <span class="n">record</span><span class="p">[</span><span class="s2">&quot;fraction&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">],</span>
        <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C1&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.4</span><span class="p">,</span> <span class="n">marker</span><span class="o">=</span><span class="s2">&quot;o&quot;</span><span class="p">,</span> <span class="n">markersize</span><span class="o">=</span><span class="mi">3</span><span class="p">,</span> <span class="n">label</span><span class="o">=</span><span class="s2">&quot;</span><span class="se">\\</span><span class="s2">% écrêtées&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_xscale</span><span class="p">(</span><span class="s2">&quot;log&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_xlabel</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;seuil $\varepsilon$&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_ylabel</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;\</span><span class="si">% d</span><span class="s2">u spectre écrêté&quot;</span><span class="p">)</span>

    <span class="n">twin</span> <span class="o">=</span> <span class="n">ax</span><span class="o">.</span><span class="n">twinx</span><span class="p">()</span>
    <span class="n">twin</span><span class="o">.</span><span class="n">plot</span><span class="p">(</span>
        <span class="n">eps_values</span><span class="p">,</span> <span class="p">[</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;loewner&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">],</span>
        <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C0&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.4</span><span class="p">,</span> <span class="n">linestyle</span><span class="o">=</span><span class="s2">&quot;:&quot;</span><span class="p">,</span> <span class="n">label</span><span class="o">=</span><span class="s2">&quot;sans </span><span class="se">\\</span><span class="s2">textsc</span><span class="si">{reeig}</span><span class="s2">&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">twin</span><span class="o">.</span><span class="n">plot</span><span class="p">(</span>
        <span class="n">eps_values</span><span class="p">,</span> <span class="p">[</span><span class="n">record</span><span class="p">[</span><span class="s2">&quot;loewner_reeig&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">record</span> <span class="ow">in</span> <span class="n">records</span><span class="p">],</span>
        <span class="n">color</span><span class="o">=</span><span class="s2">&quot;C2&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.4</span><span class="p">,</span> <span class="n">marker</span><span class="o">=</span><span class="s2">&quot;s&quot;</span><span class="p">,</span> <span class="n">markersize</span><span class="o">=</span><span class="mi">3</span><span class="p">,</span>
        <span class="n">label</span><span class="o">=</span><span class="s2">&quot;avec </span><span class="se">\\</span><span class="s2">textsc</span><span class="si">{reeig}</span><span class="s2">&quot;</span><span class="p">,</span>
    <span class="p">)</span>
    <span class="n">twin</span><span class="o">.</span><span class="n">set_yscale</span><span class="p">(</span><span class="s2">&quot;log&quot;</span><span class="p">)</span>
    <span class="n">twin</span><span class="o">.</span><span class="n">set_ylabel</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;$\max_</span><span class="si">{ij}</span><span class="s2">|\mathbf</span><span class="si">{G}</span><span class="s2">_</span><span class="si">{ij}</span><span class="s2">|$ de \textsc</span><span class="si">{logeig}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="n">handles</span><span class="p">,</span> <span class="n">labels</span> <span class="o">=</span> <span class="n">ax</span><span class="o">.</span><span class="n">get_legend_handles_labels</span><span class="p">()</span>
    <span class="n">twin_handles</span><span class="p">,</span> <span class="n">twin_labels</span> <span class="o">=</span> <span class="n">twin</span><span class="o">.</span><span class="n">get_legend_handles_labels</span><span class="p">()</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">legend</span><span class="p">(</span><span class="n">handles</span> <span class="o">+</span> <span class="n">twin_handles</span><span class="p">,</span> <span class="n">labels</span> <span class="o">+</span> <span class="n">twin_labels</span><span class="p">)</span>

    <span class="n">fig</span><span class="o">.</span><span class="n">tight_layout</span><span class="p">()</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">export</span><span class="p">:</span>
        <span class="n">stem</span> <span class="o">=</span> <span class="s2">&quot;reeig_real_selftest&quot;</span> <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">self_test</span> <span class="k">else</span> <span class="sa">f</span><span class="s2">&quot;reeig_real_</span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">dataset</span><span class="si">}</span><span class="s2">&quot;</span>
        <span class="n">figure_path</span> <span class="o">=</span> <span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">stem</span><span class="si">}</span><span class="s2">.tex&quot;</span><span class="p">)</span>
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
<span class="param-flag">--dataset</span><span class="param-type">str</span><span class="param-default">default <b>hdm05</b></span>
</div>
<p class="param-help">Which dataset of the chapter to measure.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--data-root</span><span class="param-type">str</span>
</div>
<p class="param-help">Read-only copy of the dataset; default: spdnet-datasets fetches it into its cache ($SPDNET_CACHE_DIR).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--scaling-factor</span><span class="param-type">float</span>
</div>
<p class="param-help">Passed through to the loader. The sigpro_2026 config uses 190.0 for HDM05; leaving this unset uses the loader&#x27;s own default.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--max-samples</span><span class="param-type">int</span>
</div>
<p class="param-help">Cap on the number of matrices read, for a quick pass.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--eps-values</span><span class="param-type">float</span><span class="param-default">default <b>[1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1]</b></span>
</div>
<p class="param-help">ReEig thresholds to sweep. The layer&#x27;s default is 1e-4.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--self-test</span><span class="param-type">flag</span>
</div>
<p class="param-help">Run on synthetic matrices instead of the dataset, to check that the script works before pointing it at data.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--storage_path</span><span class="param-type">str</span><span class="param-default">default <b>outputs/reeig_real</b></span>
</div>
<p class="param-help">Output directory for LaTeX exports.</p>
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
<p class="param-help">Compute device: cpu or cuda. MPS is refused, see common.py.</p>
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
<div class="plotly-wrap" data-src="../../assets/data/spdnet_reeig_real.hdm05.json" data-title="spdnet_reeig_real — hdm05"></div>
<details class="exp-params" open>
<summary>commands · hdm05 (1)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/reeig_spectrum/real_data.py --dataset hdm05</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">hdm05: 19491 matrices de taille 93
  lambda_max median  : 5.924e-02
  lambda_min median  : 7.719e-05
  conditionnement    : 8.364e+02   (chapitre: 9.1e+05)

      eps  % ecretees     Loewner      +ReEig      gain
    1e-06        0.0%   1.296e+04   1.296e+04      1.0x
    1e-05        0.0%   1.296e+04   1.296e+04      1.0x
    1e-04       89.2%   1.296e+04   1.000e+04      1.3x
    1e-03       96.8%   1.296e+04   1.000e+03     13.0x
    1e-02       98.9%   1.296e+04   1.000e+02    129.6x
    1e-01      100.0%   1.296e+04   1.000e+01   1295.6x
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.29ms
Installed 1 package in 2ms
</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_reeig_real.hyperleaf.json" data-title="spdnet_reeig_real — hyperleaf"></div>
<details class="exp-params" open>
<summary>commands · hyperleaf (1)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/reeig_spectrum/real_data.py --dataset hyperleaf</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">hyperleaf: 1590 matrices de taille 204
  lambda_max median  : 5.442e+09
  lambda_min median  : 1.285e+03
  conditionnement    : 3.979e+06   (chapitre: 6.0e+06)

      eps  % ecretees     Loewner      +ReEig      gain
    1e-06        0.0%   7.768e-04   7.768e-04      1.0x
    1e-05        0.0%   7.768e-04   7.768e-04      1.0x
    1e-04        0.0%   7.768e-04   7.768e-04      1.0x
    1e-03        0.0%   7.768e-04   7.768e-04      1.0x
    1e-02        0.0%   7.768e-04   7.768e-04      1.0x
    1e-01        0.0%   7.768e-04   7.768e-04      1.0x
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.20ms
Installed 1 package in 2ms
.venv/lib/python3.12/site-packages/spdnet_datasets/core/config.py:50: UserWarning: SPDNET_DATA_ROOT is not set: the datasets are looked for under ~/spdnet_data. Set SPDNET_DATA_ROOT, or pass data_dir=, to use another copy.
  return get_data_root() / domain / name
4-deeplearning/reeig_spectrum/real_data.py:59: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  covariances = torch.as_tensor(np.asarray(bunch.covariances))
</div>
</details>
</div>

## Config

`4-deeplearning/experiments/spdnet_reeig_real.yaml`

<a class="back-link" href="../../chapters/4-deeplearning/">← All experiments in 4 · Deep Learning</a>
