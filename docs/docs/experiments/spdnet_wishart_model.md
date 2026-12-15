<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/4-deeplearning/">4 · Deep Learning</a>
<span class="sep">/</span>
<span class="here">spdnet_wishart_model</span>
</nav>

# spdnet_wishart_model

Does the batch-norm mean matched to the Wishart model win, and by how much, as the degrees of freedom grow

**Tags:** `deeplearning`  `spdnet`  `batchnorm`  `wishart`

## Run

```sh
uv run python 4-deeplearning/wishart_model/df_sweep.py
```

<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/4-deeplearning/wishart_model/df_sweep.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">208 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">4-deeplearning/wishart_model/df_sweep.py</p>
<div class="highlight"><pre><span></span><span class="c1"># Does the mean matched to the model win, and by how much?</span>
<span class="c1">#</span>
<span class="c1"># prop:spdnet-moyennes-frechet identifies each mean of the batch-norm layer with</span>
<span class="c1"># the Fréchet mean of a geometry or a divergence: arithmetic with the left</span>
<span class="c1"># Kullback-Leibler (Wishart), harmonic with the right one (inverse Wishart), GAH</span>
<span class="c1"># with the symmetrised one. This sweep tests that head on: draw the data from a</span>
<span class="c1"># Wishart, then from an inverse Wishart, and see which mean wins as the degrees</span>
<span class="c1"># of freedom grow. As df grows both laws concentrate on their class centres and</span>
<span class="c1"># the choice of mean should matter less, so the mechanism should appear as a</span>
<span class="c1"># gradient rather than as two points.</span>
<span class="c1">#</span>
<span class="c1"># Data: spdnet_datasets.synthetic.WishartSimulator (main), whose Wishart and</span>
<span class="c1"># inverse-Wishart draws both have the class centre as arithmetic mean, so only</span>
<span class="c1"># the law changes between the two panels. Model and training are those of the</span>
<span class="c1"># eusipco_2026 simulation (src/eusipco_2026/simulation/{model,trainer}.py),</span>
<span class="c1"># ported here so that the experiment depends on the two public libraries only:</span>
<span class="c1"># BatchNorm -&gt; LogEig -&gt; Linear, SGD (Nesterov, momentum 0.9) with a linear</span>
<span class="c1"># warm-up from 1e-6 to 0.05 over 5 epochs then ReduceLROnPlateau (x0.75 after 5</span>
<span class="c1"># flat epochs), at most 150 epochs, early stopping after 50 epochs without a</span>
<span class="c1"># better validation accuracy. One deviation: the test accuracy is measured at</span>
<span class="c1"># the epoch of best validation accuracy (eusipco_2026 tested the last weights).</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">argparse</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">copy</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">os</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">collections</span><span class="w"> </span><span class="kn">import</span> <span class="n">defaultdict</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">matplotlib.pyplot</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">plt</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">torch</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">joblib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Parallel</span><span class="p">,</span> <span class="n">delayed</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.exporter</span><span class="w"> </span><span class="kn">import</span> <span class="n">save_tikz</span><span class="p">,</span> <span class="n">write_prov_sidecar</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.plot_style</span><span class="w"> </span><span class="kn">import</span> <span class="n">apply_style</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">spdnet_datasets.synthetic</span><span class="w"> </span><span class="kn">import</span> <span class="n">WishartSimulator</span><span class="p">,</span> <span class="n">create_dataloaders</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">yetanotherspdnet.nn</span><span class="w"> </span><span class="kn">import</span> <span class="n">BatchNormSPDMean</span><span class="p">,</span> <span class="n">LogEig</span>

<span class="n">MODELS</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;wishart&quot;</span><span class="p">:</span> <span class="s2">&quot;Wishart&quot;</span><span class="p">,</span> <span class="s2">&quot;inverse_wishart&quot;</span><span class="p">:</span> <span class="s2">&quot;Wishart inverse&quot;</span><span class="p">}</span>

<span class="n">MEANS</span> <span class="o">=</span> <span class="p">{</span>
    <span class="s2">&quot;arithmetic&quot;</span><span class="p">:</span> <span class="s2">&quot;arithmétique&quot;</span><span class="p">,</span>
    <span class="s2">&quot;harmonic&quot;</span><span class="p">:</span> <span class="s2">&quot;harmonique&quot;</span><span class="p">,</span>
    <span class="s2">&quot;geometric_arithmetic_harmonic&quot;</span><span class="p">:</span> <span class="sa">r</span><span class="s2">&quot;\textsc</span><span class="si">{gah}</span><span class="s2">&quot;</span><span class="p">,</span>
    <span class="s2">&quot;adaptive_geometric_arithmetic_harmonic&quot;</span><span class="p">:</span> <span class="sa">r</span><span class="s2">&quot;\textsc</span><span class="si">{armagnac}</span><span class="s2">&quot;</span><span class="p">,</span>
    <span class="s2">&quot;affine_invariant&quot;</span><span class="p">:</span> <span class="s2">&quot;géométrique&quot;</span><span class="p">,</span>
    <span class="s2">&quot;log_euclidean&quot;</span><span class="p">:</span> <span class="s2">&quot;log-euclidienne&quot;</span><span class="p">,</span>
<span class="p">}</span>


<span class="k">class</span><span class="w"> </span><span class="nc">SimpleSPDNet</span><span class="p">(</span><span class="n">torch</span><span class="o">.</span><span class="n">nn</span><span class="o">.</span><span class="n">Module</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;BatchNorm -&gt; LogEig -&gt; Linear, as in eusipco_2026.&quot;&quot;&quot;</span>

    <span class="k">def</span><span class="w"> </span><span class="fm">__init__</span><span class="p">(</span><span class="bp">self</span><span class="p">,</span> <span class="n">size</span><span class="p">,</span> <span class="n">n_classes</span><span class="p">,</span> <span class="n">mean</span><span class="p">):</span>
        <span class="nb">super</span><span class="p">()</span><span class="o">.</span><span class="fm">__init__</span><span class="p">()</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">bn</span> <span class="o">=</span> <span class="n">BatchNormSPDMean</span><span class="p">(</span><span class="n">size</span><span class="p">,</span> <span class="n">mean_type</span><span class="o">=</span><span class="n">mean</span><span class="p">)</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">logeig</span> <span class="o">=</span> <span class="n">LogEig</span><span class="p">()</span>
        <span class="bp">self</span><span class="o">.</span><span class="n">classifier</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">nn</span><span class="o">.</span><span class="n">Linear</span><span class="p">(</span><span class="n">size</span> <span class="o">*</span> <span class="n">size</span><span class="p">,</span> <span class="n">n_classes</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">torch</span><span class="o">.</span><span class="n">float64</span><span class="p">)</span>

    <span class="k">def</span><span class="w"> </span><span class="nf">forward</span><span class="p">(</span><span class="bp">self</span><span class="p">,</span> <span class="n">x</span><span class="p">):</span>
        <span class="n">x</span> <span class="o">=</span> <span class="bp">self</span><span class="o">.</span><span class="n">logeig</span><span class="p">(</span><span class="bp">self</span><span class="o">.</span><span class="n">bn</span><span class="p">(</span><span class="n">x</span><span class="p">))</span>
        <span class="k">return</span> <span class="bp">self</span><span class="o">.</span><span class="n">classifier</span><span class="p">(</span><span class="n">x</span><span class="o">.</span><span class="n">reshape</span><span class="p">(</span><span class="n">x</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="o">-</span><span class="mi">1</span><span class="p">))</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_accuracy</span><span class="p">(</span><span class="n">model</span><span class="p">,</span> <span class="n">loader</span><span class="p">):</span>
    <span class="n">model</span><span class="o">.</span><span class="n">eval</span><span class="p">()</span>
    <span class="n">correct</span> <span class="o">=</span> <span class="n">total</span> <span class="o">=</span> <span class="mi">0</span>
    <span class="k">with</span> <span class="n">torch</span><span class="o">.</span><span class="n">no_grad</span><span class="p">():</span>
        <span class="k">for</span> <span class="n">x</span><span class="p">,</span> <span class="n">y</span> <span class="ow">in</span> <span class="n">loader</span><span class="p">:</span>
            <span class="n">correct</span> <span class="o">+=</span> <span class="p">(</span><span class="n">model</span><span class="p">(</span><span class="n">x</span><span class="p">)</span><span class="o">.</span><span class="n">argmax</span><span class="p">(</span><span class="mi">1</span><span class="p">)</span> <span class="o">==</span> <span class="n">y</span><span class="p">)</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span><span class="o">.</span><span class="n">item</span><span class="p">()</span>
            <span class="n">total</span> <span class="o">+=</span> <span class="nb">len</span><span class="p">(</span><span class="n">y</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">correct</span> <span class="o">/</span> <span class="n">total</span>


<span class="k">def</span><span class="w"> </span><span class="nf">train_and_test</span><span class="p">(</span><span class="n">model</span><span class="p">,</span> <span class="n">train</span><span class="p">,</span> <span class="n">val</span><span class="p">,</span> <span class="n">test</span><span class="p">,</span> <span class="n">args</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;eusipco_2026 trainer: warm-up then plateau, early stopping on validation accuracy.&quot;&quot;&quot;</span>
    <span class="n">optimizer</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">optim</span><span class="o">.</span><span class="n">SGD</span><span class="p">(</span><span class="n">model</span><span class="o">.</span><span class="n">parameters</span><span class="p">(),</span> <span class="n">lr</span><span class="o">=</span><span class="mf">1e-6</span><span class="p">,</span> <span class="n">momentum</span><span class="o">=</span><span class="mf">0.9</span><span class="p">,</span> <span class="n">nesterov</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">criterion</span> <span class="o">=</span> <span class="n">torch</span><span class="o">.</span><span class="n">nn</span><span class="o">.</span><span class="n">CrossEntropyLoss</span><span class="p">()</span>
    <span class="n">best</span><span class="p">,</span> <span class="n">best_state</span><span class="p">,</span> <span class="n">bad</span><span class="p">,</span> <span class="n">plateau_best</span><span class="p">,</span> <span class="n">plateau_bad</span> <span class="o">=</span> <span class="o">-</span><span class="mf">1.0</span><span class="p">,</span> <span class="kc">None</span><span class="p">,</span> <span class="mi">0</span><span class="p">,</span> <span class="kc">None</span><span class="p">,</span> <span class="mi">0</span>
    <span class="n">epochs</span> <span class="o">=</span> <span class="mi">0</span>
    <span class="k">for</span> <span class="n">epoch</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="n">args</span><span class="o">.</span><span class="n">max_epochs</span> <span class="o">+</span> <span class="mi">1</span><span class="p">):</span>
        <span class="n">model</span><span class="o">.</span><span class="n">train</span><span class="p">()</span>
        <span class="k">for</span> <span class="n">x</span><span class="p">,</span> <span class="n">y</span> <span class="ow">in</span> <span class="n">train</span><span class="p">:</span>
            <span class="n">optimizer</span><span class="o">.</span><span class="n">zero_grad</span><span class="p">()</span>
            <span class="n">criterion</span><span class="p">(</span><span class="n">model</span><span class="p">(</span><span class="n">x</span><span class="p">),</span> <span class="n">y</span><span class="p">)</span><span class="o">.</span><span class="n">backward</span><span class="p">()</span>
            <span class="n">optimizer</span><span class="o">.</span><span class="n">step</span><span class="p">()</span>
        <span class="n">val_acc</span> <span class="o">=</span> <span class="n">_accuracy</span><span class="p">(</span><span class="n">model</span><span class="p">,</span> <span class="n">val</span><span class="p">)</span>
        <span class="n">epochs</span> <span class="o">=</span> <span class="n">epoch</span>
        <span class="c1"># learning rate: linear warm-up, then ReduceLROnPlateau on the validation accuracy</span>
        <span class="k">if</span> <span class="n">epoch</span> <span class="o">&lt;=</span> <span class="n">args</span><span class="o">.</span><span class="n">warmup_epochs</span><span class="p">:</span>
            <span class="n">lr</span> <span class="o">=</span> <span class="mf">1e-6</span> <span class="o">+</span> <span class="n">epoch</span> <span class="o">/</span> <span class="n">args</span><span class="o">.</span><span class="n">warmup_epochs</span> <span class="o">*</span> <span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">target_lr</span> <span class="o">-</span> <span class="mf">1e-6</span><span class="p">)</span>
        <span class="k">else</span><span class="p">:</span>
            <span class="n">lr</span> <span class="o">=</span> <span class="n">optimizer</span><span class="o">.</span><span class="n">param_groups</span><span class="p">[</span><span class="mi">0</span><span class="p">][</span><span class="s2">&quot;lr&quot;</span><span class="p">]</span>
            <span class="k">if</span> <span class="n">plateau_best</span> <span class="ow">is</span> <span class="kc">None</span> <span class="ow">or</span> <span class="n">val_acc</span> <span class="o">&gt;</span> <span class="n">plateau_best</span><span class="p">:</span>
                <span class="n">plateau_best</span><span class="p">,</span> <span class="n">plateau_bad</span> <span class="o">=</span> <span class="n">val_acc</span><span class="p">,</span> <span class="mi">0</span>
            <span class="k">else</span><span class="p">:</span>
                <span class="n">plateau_bad</span> <span class="o">+=</span> <span class="mi">1</span>
                <span class="k">if</span> <span class="n">plateau_bad</span> <span class="o">&gt;=</span> <span class="mi">5</span><span class="p">:</span>
                    <span class="n">lr</span><span class="p">,</span> <span class="n">plateau_bad</span> <span class="o">=</span> <span class="nb">max</span><span class="p">(</span><span class="n">lr</span> <span class="o">*</span> <span class="mf">0.75</span><span class="p">,</span> <span class="mf">1e-6</span><span class="p">),</span> <span class="mi">0</span>
        <span class="k">for</span> <span class="n">group</span> <span class="ow">in</span> <span class="n">optimizer</span><span class="o">.</span><span class="n">param_groups</span><span class="p">:</span>
            <span class="n">group</span><span class="p">[</span><span class="s2">&quot;lr&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">lr</span>
        <span class="k">if</span> <span class="n">val_acc</span> <span class="o">&gt;</span> <span class="n">best</span><span class="p">:</span>
            <span class="n">best</span><span class="p">,</span> <span class="n">best_state</span><span class="p">,</span> <span class="n">bad</span> <span class="o">=</span> <span class="n">val_acc</span><span class="p">,</span> <span class="n">copy</span><span class="o">.</span><span class="n">deepcopy</span><span class="p">(</span><span class="n">model</span><span class="o">.</span><span class="n">state_dict</span><span class="p">()),</span> <span class="mi">0</span>
        <span class="k">else</span><span class="p">:</span>
            <span class="n">bad</span> <span class="o">+=</span> <span class="mi">1</span>
            <span class="k">if</span> <span class="n">bad</span> <span class="o">&gt;=</span> <span class="n">args</span><span class="o">.</span><span class="n">early_stopping_patience</span><span class="p">:</span>
                <span class="k">break</span>
    <span class="n">model</span><span class="o">.</span><span class="n">load_state_dict</span><span class="p">(</span><span class="n">best_state</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">_accuracy</span><span class="p">(</span><span class="n">model</span><span class="p">,</span> <span class="n">test</span><span class="p">),</span> <span class="n">best</span><span class="p">,</span> <span class="n">epochs</span>


<span class="k">def</span><span class="w"> </span><span class="nf">one_fit</span><span class="p">(</span><span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">args</span><span class="p">):</span>
    <span class="n">torch</span><span class="o">.</span><span class="n">manual_seed</span><span class="p">(</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">torch</span><span class="o">.</span><span class="n">set_num_threads</span><span class="p">(</span><span class="mi">1</span><span class="p">)</span>
    <span class="n">simulator</span> <span class="o">=</span> <span class="n">WishartSimulator</span><span class="p">(</span>
        <span class="n">n_features</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">matrix_size</span><span class="p">,</span> <span class="n">n_classes</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">n_classes</span><span class="p">,</span>
        <span class="n">n_per_class</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">n_samples_per_class</span><span class="p">,</span> <span class="n">distribution</span><span class="o">=</span><span class="n">law</span><span class="p">,</span> <span class="n">df</span><span class="o">=</span><span class="n">df</span><span class="p">,</span>
        <span class="n">class_centres</span><span class="o">=</span><span class="s2">&quot;spectral&quot;</span><span class="p">,</span>
        <span class="n">centre_options</span><span class="o">=</span><span class="p">{</span><span class="s2">&quot;conditioning&quot;</span><span class="p">:</span> <span class="n">args</span><span class="o">.</span><span class="n">conditioning</span><span class="p">,</span>
                        <span class="s2">&quot;class_separation_ratio&quot;</span><span class="p">:</span> <span class="n">args</span><span class="o">.</span><span class="n">separation</span><span class="p">},</span>
    <span class="p">)</span>
    <span class="n">result</span> <span class="o">=</span> <span class="n">simulator</span><span class="o">.</span><span class="n">sample</span><span class="p">(</span><span class="n">seed</span><span class="o">=</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">train</span><span class="p">,</span> <span class="n">val</span><span class="p">,</span> <span class="n">test</span><span class="p">,</span> <span class="n">n_classes</span> <span class="o">=</span> <span class="n">create_dataloaders</span><span class="p">(</span>
        <span class="n">result</span><span class="o">.</span><span class="n">data</span><span class="p">,</span> <span class="n">result</span><span class="o">.</span><span class="n">labels</span><span class="p">,</span> <span class="n">batch_size</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">batch_size</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">model</span> <span class="o">=</span> <span class="n">SimpleSPDNet</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">matrix_size</span><span class="p">,</span> <span class="n">n_classes</span><span class="p">,</span> <span class="n">mean</span><span class="p">)</span>
    <span class="n">test_acc</span><span class="p">,</span> <span class="n">val_acc</span><span class="p">,</span> <span class="n">epochs</span> <span class="o">=</span> <span class="n">train_and_test</span><span class="p">(</span><span class="n">model</span><span class="p">,</span> <span class="n">train</span><span class="p">,</span> <span class="n">val</span><span class="p">,</span> <span class="n">test</span><span class="p">,</span> <span class="n">args</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">test_acc</span><span class="p">,</span> <span class="n">val_acc</span><span class="p">,</span> <span class="n">epochs</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">parser</span> <span class="o">=</span> <span class="n">argparse</span><span class="o">.</span><span class="n">ArgumentParser</span><span class="p">(</span>
        <span class="s2">&quot;Accuracy of each batch-norm mean against the degrees of freedom of the &quot;</span>
        <span class="s2">&quot;Wishart / inverse-Wishart model that generated the data.&quot;</span>
    <span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--df&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="mi">72</span><span class="p">,</span> <span class="mi">96</span><span class="p">,</span> <span class="mi">160</span><span class="p">,</span> <span class="mi">320</span><span class="p">,</span> <span class="mi">640</span><span class="p">],</span>
                        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Degrees of freedom (&gt; matrix_size + 1 for the inverse Wishart).&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--means&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="nb">list</span><span class="p">(</span><span class="n">MEANS</span><span class="p">))</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--matrix-size&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">64</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-classes&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">3</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-samples-per-class&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">120</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--conditioning&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">100.0</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--separation&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.3</span><span class="p">,</span>
                        <span class="n">help</span><span class="o">=</span><span class="s2">&quot;class_separation_ratio of spectral_centres. 0.01 (its default) leaves</span><span class="se">\n</span><span class="s2">&quot;</span>
                             <span class="s2">&quot;the classes at chance; 0.3 gives 50 to 95 </span><span class="si">%%</span><span class="s2"> across df (calibrated 2026-12-14).&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--seeds&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;+&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="p">[</span><span class="mi">42</span><span class="p">,</span> <span class="mi">123</span><span class="p">,</span> <span class="mi">456</span><span class="p">,</span> <span class="mi">789</span><span class="p">,</span> <span class="mi">1011</span><span class="p">])</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--batch-size&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">16</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--max-epochs&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">150</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--warmup-epochs&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">5</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--target-lr&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">0.05</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--early-stopping-patience&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">50</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--n-jobs&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">8</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--storage_path&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;outputs/wishart_model&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--show-interactive&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="s2">&quot;store_true&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--export&quot;</span><span class="p">,</span> <span class="n">action</span><span class="o">=</span><span class="n">argparse</span><span class="o">.</span><span class="n">BooleanOptionalAction</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--axis_width&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;0.45</span><span class="se">\\</span><span class="s2">textwidth&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--axis_height&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">str</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;4.6cm&quot;</span><span class="p">)</span>
    <span class="n">parser</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--seed&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">42</span><span class="p">,</span> <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Unused; for provenance.&quot;</span><span class="p">)</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parser</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>

    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">show_interactive</span><span class="p">:</span>
        <span class="n">apply_style</span><span class="p">()</span>
    <span class="n">os</span><span class="o">.</span><span class="n">makedirs</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="n">exist_ok</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>

    <span class="n">jobs</span> <span class="o">=</span> <span class="p">[(</span><span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">seed</span><span class="p">)</span> <span class="k">for</span> <span class="n">df</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">df</span> <span class="k">for</span> <span class="n">law</span> <span class="ow">in</span> <span class="n">MODELS</span>
            <span class="k">for</span> <span class="n">mean</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span> <span class="k">for</span> <span class="n">seed</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">seeds</span><span class="p">]</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="nb">len</span><span class="p">(</span><span class="n">jobs</span><span class="p">)</span><span class="si">}</span><span class="s2"> fits on </span><span class="si">{</span><span class="n">args</span><span class="o">.</span><span class="n">n_jobs</span><span class="si">}</span><span class="s2"> processes&quot;</span><span class="p">,</span> <span class="n">flush</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">rows</span> <span class="o">=</span> <span class="n">Parallel</span><span class="p">(</span><span class="n">n_jobs</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">n_jobs</span><span class="p">,</span> <span class="n">verbose</span><span class="o">=</span><span class="mi">10</span><span class="p">)(</span>
        <span class="n">delayed</span><span class="p">(</span><span class="n">one_fit</span><span class="p">)(</span><span class="o">*</span><span class="n">job</span><span class="p">,</span> <span class="n">args</span><span class="p">)</span> <span class="k">for</span> <span class="n">job</span> <span class="ow">in</span> <span class="n">jobs</span><span class="p">)</span>

    <span class="n">accuracies</span> <span class="o">=</span> <span class="n">defaultdict</span><span class="p">(</span><span class="nb">list</span><span class="p">)</span>
    <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="s2">&quot;fits.tsv&quot;</span><span class="p">),</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
        <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="s2">&quot;df</span><span class="se">\t</span><span class="s2">law</span><span class="se">\t</span><span class="s2">mean</span><span class="se">\t</span><span class="s2">seed</span><span class="se">\t</span><span class="s2">test_acc</span><span class="se">\t</span><span class="s2">best_val_acc</span><span class="se">\t</span><span class="s2">epochs</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">,</span> <span class="n">seed</span><span class="p">,</span> <span class="n">acc</span><span class="p">,</span> <span class="n">val</span><span class="p">,</span> <span class="n">ep</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">:</span>
            <span class="n">accuracies</span><span class="p">[(</span><span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">)]</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">acc</span><span class="p">)</span>
            <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">df</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">law</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">mean</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">seed</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">acc</span><span class="si">:</span><span class="s2">.4f</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">val</span><span class="si">:</span><span class="s2">.4f</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">ep</span><span class="si">}</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="n">fig</span><span class="p">,</span> <span class="n">axes</span> <span class="o">=</span> <span class="n">plt</span><span class="o">.</span><span class="n">subplots</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">,</span> <span class="n">figsize</span><span class="o">=</span><span class="p">(</span><span class="mf">6.8</span><span class="p">,</span> <span class="mf">3.4</span><span class="p">),</span> <span class="n">sharey</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="k">for</span> <span class="n">axis</span><span class="p">,</span> <span class="p">(</span><span class="n">law</span><span class="p">,</span> <span class="n">title</span><span class="p">)</span> <span class="ow">in</span> <span class="nb">zip</span><span class="p">(</span><span class="n">axes</span><span class="p">,</span> <span class="n">MODELS</span><span class="o">.</span><span class="n">items</span><span class="p">()):</span>
        <span class="k">for</span> <span class="n">index</span><span class="p">,</span> <span class="n">mean</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">):</span>
            <span class="n">mu</span> <span class="o">=</span> <span class="p">[</span><span class="mi">100</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">accuracies</span><span class="p">[(</span><span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">)])</span> <span class="k">for</span> <span class="n">df</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">df</span><span class="p">]</span>
            <span class="n">sd</span> <span class="o">=</span> <span class="p">[</span><span class="mi">100</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">std</span><span class="p">(</span><span class="n">accuracies</span><span class="p">[(</span><span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">mean</span><span class="p">)])</span> <span class="k">for</span> <span class="n">df</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">df</span><span class="p">]</span>
            <span class="n">axis</span><span class="o">.</span><span class="n">errorbar</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">df</span><span class="p">,</span> <span class="n">mu</span><span class="p">,</span> <span class="n">yerr</span><span class="o">=</span><span class="n">sd</span><span class="p">,</span> <span class="n">color</span><span class="o">=</span><span class="sa">f</span><span class="s2">&quot;C</span><span class="si">{</span><span class="n">index</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">1.3</span><span class="p">,</span>
                          <span class="n">marker</span><span class="o">=</span><span class="s2">&quot;o&quot;</span><span class="p">,</span> <span class="n">markersize</span><span class="o">=</span><span class="mi">3</span><span class="p">,</span> <span class="n">capsize</span><span class="o">=</span><span class="mi">2</span><span class="p">,</span> <span class="n">label</span><span class="o">=</span><span class="n">MEANS</span><span class="p">[</span><span class="n">mean</span><span class="p">])</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_xscale</span><span class="p">(</span><span class="s2">&quot;log&quot;</span><span class="p">)</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_xlabel</span><span class="p">(</span><span class="s2">&quot;degrés de liberté&quot;</span><span class="p">)</span>
        <span class="n">axis</span><span class="o">.</span><span class="n">set_title</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;données </span><span class="si">{</span><span class="n">title</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="n">axes</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span><span class="o">.</span><span class="n">set_ylabel</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;précision de test (\%)&quot;</span><span class="p">)</span>
    <span class="n">axes</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span><span class="o">.</span><span class="n">legend</span><span class="p">()</span>
    <span class="n">fig</span><span class="o">.</span><span class="n">tight_layout</span><span class="p">()</span>

    <span class="nb">print</span><span class="p">()</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="s1">&#39;df&#39;</span><span class="si">:</span><span class="s2">&gt;6s</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="s1">&#39;loi&#39;</span><span class="si">:</span><span class="s2">&gt;16s</span><span class="si">}</span><span class="s2">  &quot;</span> <span class="o">+</span> <span class="s2">&quot;  &quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">MEANS</span><span class="p">[</span><span class="n">m</span><span class="p">][:</span><span class="mi">12</span><span class="p">]</span><span class="si">:</span><span class="s2">&gt;13s</span><span class="si">}</span><span class="s2">&quot;</span> <span class="k">for</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">))</span>
    <span class="k">for</span> <span class="n">df</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">df</span><span class="p">:</span>
        <span class="k">for</span> <span class="n">law</span><span class="p">,</span> <span class="n">title</span> <span class="ow">in</span> <span class="n">MODELS</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
            <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">df</span><span class="si">:</span><span class="s2">6d</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">title</span><span class="si">:</span><span class="s2">&gt;16s</span><span class="si">}</span><span class="s2">  &quot;</span> <span class="o">+</span> <span class="s2">&quot;  &quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span>
                <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="mi">100</span><span class="w"> </span><span class="o">*</span><span class="w"> </span><span class="n">np</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">accuracies</span><span class="p">[(</span><span class="n">df</span><span class="p">,</span><span class="w"> </span><span class="n">law</span><span class="p">,</span><span class="w"> </span><span class="n">m</span><span class="p">)])</span><span class="si">:</span><span class="s2">12.1f</span><span class="si">}</span><span class="s2">%&quot;</span> <span class="k">for</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">))</span>

    <span class="n">np</span><span class="o">.</span><span class="n">savez</span><span class="p">(</span>
        <span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="s2">&quot;results.npz&quot;</span><span class="p">),</span>
        <span class="n">df</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">df</span><span class="p">),</span> <span class="n">means</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">),</span> <span class="n">models</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">(</span><span class="nb">list</span><span class="p">(</span><span class="n">MODELS</span><span class="p">)),</span>
        <span class="n">accuracies</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([[[</span><span class="n">accuracies</span><span class="p">[(</span><span class="n">df</span><span class="p">,</span> <span class="n">law</span><span class="p">,</span> <span class="n">m</span><span class="p">)]</span> <span class="k">for</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">means</span><span class="p">]</span>
                              <span class="k">for</span> <span class="n">law</span> <span class="ow">in</span> <span class="n">MODELS</span><span class="p">]</span> <span class="k">for</span> <span class="n">df</span> <span class="ow">in</span> <span class="n">args</span><span class="o">.</span><span class="n">df</span><span class="p">]),</span>
    <span class="p">)</span>
    <span class="k">if</span> <span class="n">args</span><span class="o">.</span><span class="n">export</span><span class="p">:</span>
        <span class="n">figure_path</span> <span class="o">=</span> <span class="n">os</span><span class="o">.</span><span class="n">path</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">,</span> <span class="s2">&quot;wishart_model.tex&quot;</span><span class="p">)</span>
        <span class="n">save_tikz</span><span class="p">(</span><span class="n">figure_path</span><span class="p">,</span> <span class="n">axis_width</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">axis_width</span><span class="p">,</span> <span class="n">axis_height</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">axis_height</span><span class="p">)</span>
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
<span class="param-flag">--df</span><span class="param-type">int</span><span class="param-default">default <b>[72, 96, 160, 320, 640]</b></span>
</div>
<p class="param-help">Degrees of freedom (&gt; matrix_size + 1 for the inverse Wishart).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--means</span><span class="param-type">str</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--matrix-size</span><span class="param-type">int</span><span class="param-default">default <b>64</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-classes</span><span class="param-type">int</span><span class="param-default">default <b>3</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-samples-per-class</span><span class="param-type">int</span><span class="param-default">default <b>120</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--conditioning</span><span class="param-type">float</span><span class="param-default">default <b>100.0</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--separation</span><span class="param-type">float</span><span class="param-default">default <b>0.3</b></span>
</div>
<p class="param-help">class_separation_ratio of spectral_centres. 0.01 (its default) leaves
the classes at chance; 0.3 gives 50 to 95 %% across df (calibrated 2026-12-14).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--seeds</span><span class="param-type">int</span><span class="param-default">default <b>[42, 123, 456, 789, 1011]</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--batch-size</span><span class="param-type">int</span><span class="param-default">default <b>16</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--max-epochs</span><span class="param-type">int</span><span class="param-default">default <b>150</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--warmup-epochs</span><span class="param-type">int</span><span class="param-default">default <b>5</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--target-lr</span><span class="param-type">float</span><span class="param-default">default <b>0.05</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--early-stopping-patience</span><span class="param-type">int</span><span class="param-default">default <b>50</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--n-jobs</span><span class="param-type">int</span><span class="param-default">default <b>8</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--storage_path</span><span class="param-type">str</span><span class="param-default">default <b>outputs/wishart_model</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--show-interactive</span><span class="param-type">flag</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--export</span><span class="param-default">default <b>True</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--axis_width</span><span class="param-type">str</span><span class="param-default">default <b>0.45\textwidth</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--axis_height</span><span class="param-type">str</span><span class="param-default">default <b>4.6cm</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--seed</span><span class="param-type">int</span><span class="param-default">default <b>42</b></span>
</div>
<p class="param-help">Unused; for provenance.</p>
</div>
</div>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_wishart_model.json" data-title="spdnet_wishart_model"></div>
<details class="exp-params" open>
<summary>commands · spdnet_wishart_model (1)</summary>
<div class="exp-log-text"># commit 959b9b7
uv run python 4-deeplearning/wishart_model/df_sweep.py</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">300 fits on 8 processes

    df              loi   arithmétique     harmonique   \textsc{gah}   \textsc{arma    géométrique   log-euclidie
    72          Wishart          45.8%          50.0%          44.7%          49.2%          45.0%          44.7%
    72  Wishart inverse          48.9%          40.3%          46.7%          45.6%          46.9%          46.1%
    96          Wishart          51.9%          56.4%          54.7%          53.6%          53.3%          54.4%
    96  Wishart inverse          56.9%          52.8%          55.6%          54.2%          55.3%          55.6%
   160          Wishart          62.8%          64.7%          66.1%          67.8%          66.4%          64.4%
   160  Wishart inverse          65.8%          62.8%          66.1%          66.7%          65.6%          65.6%
   320          Wishart          75.3%          75.8%          73.9%          75.3%          76.4%          76.4%
   320  Wishart inverse          77.8%          73.9%          76.9%          72.8%          72.2%          72.8%
   640          Wishart          91.7%          91.7%          91.1%          91.9%          92.2%          92.2%
   640  Wishart inverse          91.4%          91.4%          91.4%          93.1%          93.1%          92.2%
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">Uninstalled 1 package in 0.62ms
Installed 1 package in 47ms
[Parallel(n_jobs=8)]: Using backend LokyBackend with 8 concurrent workers.
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
.venv/lib/python3.12/site-packages/torch/autograd/graph.py:1113: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12020). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
[Parallel(n_jobs=8)]: Done   2 tasks      | elapsed:   35.4s
[Parallel(n_jobs=8)]: Done   9 tasks      | elapsed:  1.1min
[Parallel(n_jobs=8)]: Done  16 tasks      | elapsed:  1.5min
[Parallel(n_jobs=8)]: Done  25 tasks      | elapsed:  2.7min
[Parallel(n_jobs=8)]: Done  34 tasks      | elapsed:  3.3min
[Parallel(n_jobs=8)]: Done  45 tasks      | elapsed:  4.1min
[Parallel(n_jobs=8)]: Done  56 tasks      | elapsed:  5.6min
[Parallel(n_jobs=8)]: Done  69 tasks      | elapsed:  6.7min
[Parallel(n_jobs=8)]: Done  82 tasks      | elapsed:  8.3min
[Parallel(n_jobs=8)]: Done  97 tasks      | elapsed:  9.6min
[Parallel(n_jobs=8)]: Done 112 tasks      | elapsed: 11.2min
[Parallel(n_jobs=8)]: Done 129 tasks      | elapsed: 12.4min
[Parallel(n_jobs=8)]: Done 146 tasks      | elapsed: 14.5min
[Parallel(n_jobs=8)]: Done 165 tasks      | elapsed: 16.0min
[Parallel(n_jobs=8)]: Done 184 tasks      | elapsed: 17.8min
[Parallel(n_jobs=8)]: Done 205 tasks      | elapsed: 19.9min
[Parallel(n_jobs=8)]: Done 226 tasks      | elapsed: 21.4min
[Parallel(n_jobs=8)]: Done 249 tasks      | elapsed: 23.5min
[Parallel(n_jobs=8)]: Done 272 tasks      | elapsed: 26.1min
[Parallel(n_jobs=8)]: Done 300 out of 300 | elapsed: 29.1min finished
</div>
</details>
</div>

## Config

`4-deeplearning/experiments/spdnet_wishart_model.yaml`

<a class="back-link" href="../../chapters/4-deeplearning/">← All experiments in 4 · Deep Learning</a>
