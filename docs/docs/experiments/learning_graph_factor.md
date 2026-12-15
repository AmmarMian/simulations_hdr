<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/3-learning/">3 · Learning</a>
<span class="sep">/</span>
<span class="here">learning_graph_factor</span>
</nav>

# learning_graph_factor

ECML23 graph models (GGM, EGM, GGFM, EGFM) under a pre-registered protocol — nested cross-validation, full normalised densities, GNSS held-out likelihood and synthetic edge recovery

**Tags:** `learning`  `graphs`  `elliptical`  `factor-model`

## Run

```sh
uv run python 3-learning/graph_factor/protocol.py run {gnss,synth} <out dir> --workers 24
```

<span class="marginnote">
  <span class="mn-label">Run · graphes-valides</span>
  <code>2 commands, listed below</code><br>
  <span class="mn-date">55da3c8 · 2026-12-11</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · protocole-ecml</span>
  <code>4 commands, listed below</code><br>
  <span class="mn-date">55da3c8 · 2026-12-11</span>
</span>


<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/3-learning/graph_factor/protocol.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">288 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">3-learning/graph_factor/protocol.py</p>
<div class="highlight"><pre><span></span><span class="sd">&quot;&quot;&quot;Clean protocol for ECML23 graph models under nested cross-validation.</span>

<span class="sd">One *job* fits one lambda path for one (data set, fold, geometry, nu, k) and</span>
<span class="sd">writes its raw results to ``&lt;out&gt;/&lt;job id&gt;.pkl``. Selection and scoring are done</span>
<span class="sd">afterwards by ``aggregate.py`` from validation scores only.</span>

<span class="sd">    python protocol.py list  gnss|synth                 # print the job count</span>
<span class="sd">    python protocol.py run   gnss|synth OUT --workers 20 [--limit N] [--shard i/m]</span>
<span class="sd">&quot;&quot;&quot;</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">__future__</span><span class="w"> </span><span class="kn">import</span> <span class="n">annotations</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">argparse</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">itertools</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">math</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">os</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">pickle</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">sys</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">time</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">pathlib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Path</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">scipy.special</span><span class="w"> </span><span class="kn">import</span> <span class="n">gammaln</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.learning.graphs</span><span class="w"> </span><span class="kn">import</span> <span class="n">learn_graph</span>

<span class="n">HERE</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="vm">__file__</span><span class="p">)</span><span class="o">.</span><span class="n">resolve</span><span class="p">()</span><span class="o">.</span><span class="n">parent</span>
<span class="n">DATA</span> <span class="o">=</span> <span class="n">HERE</span><span class="o">.</span><span class="n">parents</span><span class="p">[</span><span class="mi">1</span><span class="p">]</span> <span class="o">/</span> <span class="s2">&quot;data&quot;</span> <span class="o">/</span> <span class="s2">&quot;graphs&quot;</span>

<span class="n">LAMBDAS</span> <span class="o">=</span> <span class="p">[</span><span class="mf">0.0</span><span class="p">]</span> <span class="o">+</span> <span class="nb">list</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">geomspace</span><span class="p">(</span><span class="mf">1e-3</span><span class="p">,</span> <span class="mf">0.3</span><span class="p">,</span> <span class="mi">7</span><span class="p">))</span>
<span class="n">EPS</span> <span class="o">=</span> <span class="mf">1e-3</span>
<span class="n">MAX_IT</span> <span class="o">=</span> <span class="mi">20000</span>
<span class="n">GRAD_TOL</span> <span class="o">=</span> <span class="mf">1e-6</span>
<span class="c1"># Factor models are solved as Sigma = L L^T + diag(exp(s)) by L-BFGS</span>
<span class="c1"># (hdrlib geometry &quot;lowrank&quot;): same model and cost as the quotient manifold,</span>
<span class="c1"># 2 to 10 times faster. From k = 10 on the cost has several local minima, so</span>
<span class="c1"># the path is run from N_STARTS starting points (PCA + random) and, for each</span>
<span class="c1"># lambda, the point with the lowest training cost is kept.</span>
<span class="n">MULTI_START_MIN_RANK</span> <span class="o">=</span> <span class="mi">10</span>
<span class="n">N_STARTS</span> <span class="o">=</span> <span class="mi">5</span>

<span class="n">GNSS</span> <span class="o">=</span> <span class="nb">dict</span><span class="p">(</span><span class="n">nus</span><span class="o">=</span><span class="p">[</span><span class="n">math</span><span class="o">.</span><span class="n">inf</span><span class="p">,</span> <span class="mf">30.0</span><span class="p">,</span> <span class="mf">10.0</span><span class="p">,</span> <span class="mf">5.0</span><span class="p">,</span> <span class="mf">3.0</span><span class="p">],</span> <span class="n">ranks</span><span class="o">=</span><span class="p">[</span><span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">,</span> <span class="mi">3</span><span class="p">,</span> <span class="mi">4</span><span class="p">,</span> <span class="mi">6</span><span class="p">,</span> <span class="mi">8</span><span class="p">,</span> <span class="mi">12</span><span class="p">,</span> <span class="mi">16</span><span class="p">],</span>
            <span class="n">outer</span><span class="o">=</span><span class="mi">5</span><span class="p">,</span> <span class="n">inner</span><span class="o">=</span><span class="mi">4</span><span class="p">,</span> <span class="n">gap</span><span class="o">=</span><span class="mi">10</span><span class="p">,</span> <span class="n">max_missing</span><span class="o">=</span><span class="mf">0.20</span><span class="p">)</span>
<span class="n">SYNTH</span> <span class="o">=</span> <span class="nb">dict</span><span class="p">(</span><span class="n">nus</span><span class="o">=</span><span class="p">[</span><span class="n">math</span><span class="o">.</span><span class="n">inf</span><span class="p">,</span> <span class="mf">10.0</span><span class="p">,</span> <span class="mf">3.0</span><span class="p">],</span> <span class="n">ranks</span><span class="o">=</span><span class="p">[</span><span class="mi">5</span><span class="p">,</span> <span class="mi">10</span><span class="p">,</span> <span class="mi">20</span><span class="p">],</span> <span class="n">inner</span><span class="o">=</span><span class="mi">4</span><span class="p">,</span>
             <span class="n">graphs</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;BA&quot;</span><span class="p">,</span> <span class="s2">&quot;ER&quot;</span><span class="p">,</span> <span class="s2">&quot;WS&quot;</span><span class="p">,</span> <span class="s2">&quot;RG&quot;</span><span class="p">],</span> <span class="n">dists</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;gauss&quot;</span><span class="p">,</span> <span class="s2">&quot;t3&quot;</span><span class="p">],</span> <span class="n">ns</span><span class="o">=</span><span class="p">[</span><span class="mi">105</span><span class="p">,</span> <span class="mi">500</span><span class="p">],</span>
             <span class="n">trials</span><span class="o">=</span><span class="mi">10</span><span class="p">,</span> <span class="n">p</span><span class="o">=</span><span class="mi">50</span><span class="p">)</span>


<span class="c1"># ── densities ─────────────────────────────────────────────────────────────────</span>


<span class="k">def</span><span class="w"> </span><span class="nf">logpdf_marginal</span><span class="p">(</span><span class="n">X</span><span class="p">,</span> <span class="n">sigma</span><span class="p">,</span> <span class="n">nu</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Log-density of each row of X (NaN = unobserved) under N(0, Sigma) or</span>
<span class="sd">    t_nu(0, Sigma), marginalised on the observed coordinates (exact for both).&quot;&quot;&quot;</span>
    <span class="n">out</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">full</span><span class="p">(</span><span class="n">X</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="n">np</span><span class="o">.</span><span class="n">nan</span><span class="p">)</span>
    <span class="n">observed</span> <span class="o">=</span> <span class="o">~</span><span class="n">np</span><span class="o">.</span><span class="n">isnan</span><span class="p">(</span><span class="n">X</span><span class="p">)</span>
    <span class="n">patterns</span> <span class="o">=</span> <span class="p">{}</span>
    <span class="k">for</span> <span class="n">i</span><span class="p">,</span> <span class="n">row</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">observed</span><span class="p">):</span>
        <span class="n">patterns</span><span class="o">.</span><span class="n">setdefault</span><span class="p">(</span><span class="n">row</span><span class="o">.</span><span class="n">tobytes</span><span class="p">(),</span> <span class="p">[])</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">i</span><span class="p">)</span>
    <span class="k">for</span> <span class="n">key</span><span class="p">,</span> <span class="n">rows</span> <span class="ow">in</span> <span class="n">patterns</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
        <span class="n">o</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">frombuffer</span><span class="p">(</span><span class="n">key</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="nb">bool</span><span class="p">)</span>
        <span class="k">if</span> <span class="ow">not</span> <span class="n">o</span><span class="o">.</span><span class="n">any</span><span class="p">():</span>
            <span class="k">continue</span>
        <span class="n">x</span> <span class="o">=</span> <span class="n">X</span><span class="p">[</span><span class="n">np</span><span class="o">.</span><span class="n">ix_</span><span class="p">(</span><span class="n">rows</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">flatnonzero</span><span class="p">(</span><span class="n">o</span><span class="p">))]</span>
        <span class="n">s</span> <span class="o">=</span> <span class="n">sigma</span><span class="p">[</span><span class="n">np</span><span class="o">.</span><span class="n">ix_</span><span class="p">(</span><span class="n">o</span><span class="p">,</span> <span class="n">o</span><span class="p">)]</span>
        <span class="n">q</span> <span class="o">=</span> <span class="n">o</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span>
        <span class="n">_</span><span class="p">,</span> <span class="n">ld</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">slogdet</span><span class="p">(</span><span class="n">s</span><span class="p">)</span>
        <span class="n">a</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">sum</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">solve</span><span class="p">(</span><span class="n">s</span><span class="p">,</span> <span class="n">x</span><span class="o">.</span><span class="n">T</span><span class="p">)</span><span class="o">.</span><span class="n">T</span> <span class="o">*</span> <span class="n">x</span><span class="p">,</span> <span class="n">axis</span><span class="o">=</span><span class="mi">1</span><span class="p">)</span>
        <span class="k">if</span> <span class="n">math</span><span class="o">.</span><span class="n">isinf</span><span class="p">(</span><span class="n">nu</span><span class="p">):</span>
            <span class="n">out</span><span class="p">[</span><span class="n">rows</span><span class="p">]</span> <span class="o">=</span> <span class="o">-</span><span class="mf">0.5</span> <span class="o">*</span> <span class="p">(</span><span class="n">q</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">log</span><span class="p">(</span><span class="mi">2</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">pi</span><span class="p">)</span> <span class="o">+</span> <span class="n">ld</span> <span class="o">+</span> <span class="n">a</span><span class="p">)</span>
        <span class="k">else</span><span class="p">:</span>
            <span class="n">out</span><span class="p">[</span><span class="n">rows</span><span class="p">]</span> <span class="o">=</span> <span class="p">(</span><span class="n">gammaln</span><span class="p">((</span><span class="n">nu</span> <span class="o">+</span> <span class="n">q</span><span class="p">)</span> <span class="o">/</span> <span class="mi">2</span><span class="p">)</span> <span class="o">-</span> <span class="n">gammaln</span><span class="p">(</span><span class="n">nu</span> <span class="o">/</span> <span class="mi">2</span><span class="p">)</span> <span class="o">-</span> <span class="n">q</span> <span class="o">/</span> <span class="mi">2</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">log</span><span class="p">(</span><span class="n">nu</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">pi</span><span class="p">)</span>
                         <span class="o">-</span> <span class="mf">0.5</span> <span class="o">*</span> <span class="n">ld</span> <span class="o">-</span> <span class="p">(</span><span class="n">nu</span> <span class="o">+</span> <span class="n">q</span><span class="p">)</span> <span class="o">/</span> <span class="mi">2</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">log1p</span><span class="p">(</span><span class="n">a</span> <span class="o">/</span> <span class="n">nu</span><span class="p">))</span>
    <span class="k">return</span> <span class="n">out</span>


<span class="c1"># ── GNSS ──────────────────────────────────────────────────────────────────────</span>


<span class="k">def</span><span class="w"> </span><span class="nf">gnss_increments</span><span class="p">():</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Daily increments (days x stations), NaN where either day is missing;</span>
<span class="sd">    stations with more than ``max_missing`` missing increments dropped.&quot;&quot;&quot;</span>
    <span class="n">pos</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">load</span><span class="p">(</span><span class="n">DATA</span> <span class="o">/</span> <span class="s2">&quot;gps_up.npy&quot;</span><span class="p">)</span>              <span class="c1"># stations x days (incl. empty days)</span>
    <span class="n">inc</span> <span class="o">=</span> <span class="p">(</span><span class="n">pos</span><span class="p">[:,</span> <span class="mi">1</span><span class="p">:]</span> <span class="o">-</span> <span class="n">pos</span><span class="p">[:,</span> <span class="p">:</span><span class="o">-</span><span class="mi">1</span><span class="p">])</span><span class="o">.</span><span class="n">T</span>              <span class="c1"># NaN propagates</span>
    <span class="n">keep_days</span> <span class="o">=</span> <span class="o">~</span><span class="n">np</span><span class="o">.</span><span class="n">all</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">isnan</span><span class="p">(</span><span class="n">inc</span><span class="p">),</span> <span class="n">axis</span><span class="o">=</span><span class="mi">1</span><span class="p">)</span>
    <span class="n">inc</span> <span class="o">=</span> <span class="n">inc</span><span class="p">[</span><span class="n">keep_days</span><span class="p">]</span>
    <span class="n">keep</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">isnan</span><span class="p">(</span><span class="n">inc</span><span class="p">)</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">)</span> <span class="o">&lt;=</span> <span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;max_missing&quot;</span><span class="p">]</span>
    <span class="k">return</span> <span class="n">inc</span><span class="p">[:,</span> <span class="n">keep</span><span class="p">],</span> <span class="n">np</span><span class="o">.</span><span class="n">flatnonzero</span><span class="p">(</span><span class="n">keep</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">blocked_folds</span><span class="p">(</span><span class="n">index</span><span class="p">,</span> <span class="n">n_folds</span><span class="p">,</span> <span class="n">gap</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Contiguous folds of ``index``; training excludes ``gap`` positions on each side.&quot;&quot;&quot;</span>
    <span class="n">blocks</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">array_split</span><span class="p">(</span><span class="n">index</span><span class="p">,</span> <span class="n">n_folds</span><span class="p">)</span>
    <span class="n">folds</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="k">for</span> <span class="n">b</span> <span class="ow">in</span> <span class="n">blocks</span><span class="p">:</span>
        <span class="n">lo</span><span class="p">,</span> <span class="n">hi</span> <span class="o">=</span> <span class="n">b</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span> <span class="o">-</span> <span class="n">gap</span><span class="p">,</span> <span class="n">b</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span> <span class="o">+</span> <span class="n">gap</span>
        <span class="n">train</span> <span class="o">=</span> <span class="n">index</span><span class="p">[(</span><span class="n">index</span> <span class="o">&lt;</span> <span class="n">lo</span><span class="p">)</span> <span class="o">|</span> <span class="p">(</span><span class="n">index</span> <span class="o">&gt;</span> <span class="n">hi</span><span class="p">)]</span>
        <span class="n">folds</span><span class="o">.</span><span class="n">append</span><span class="p">((</span><span class="n">train</span><span class="p">,</span> <span class="n">b</span><span class="p">))</span>
    <span class="k">return</span> <span class="n">folds</span>


<span class="k">def</span><span class="w"> </span><span class="nf">standardise</span><span class="p">(</span><span class="n">train</span><span class="p">,</span> <span class="o">*</span><span class="n">others</span><span class="p">):</span>
    <span class="n">complete</span> <span class="o">=</span> <span class="n">train</span><span class="p">[</span><span class="o">~</span><span class="n">np</span><span class="o">.</span><span class="n">isnan</span><span class="p">(</span><span class="n">train</span><span class="p">)</span><span class="o">.</span><span class="n">any</span><span class="p">(</span><span class="n">axis</span><span class="o">=</span><span class="mi">1</span><span class="p">)]</span>
    <span class="n">mu</span><span class="p">,</span> <span class="n">sd</span> <span class="o">=</span> <span class="n">complete</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">),</span> <span class="n">complete</span><span class="o">.</span><span class="n">std</span><span class="p">(</span><span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">)</span>
    <span class="k">return</span> <span class="p">[(</span><span class="n">z</span> <span class="o">-</span> <span class="n">mu</span><span class="p">)</span> <span class="o">/</span> <span class="n">sd</span> <span class="k">for</span> <span class="n">z</span> <span class="ow">in</span> <span class="p">(</span><span class="n">train</span><span class="p">,)</span> <span class="o">+</span> <span class="n">others</span><span class="p">]</span>


<span class="c1"># ── synthetic ─────────────────────────────────────────────────────────────────</span>


<span class="k">def</span><span class="w"> </span><span class="nf">synth_dataset</span><span class="p">(</span><span class="n">graph</span><span class="p">,</span> <span class="n">dist</span><span class="p">,</span> <span class="n">n</span><span class="p">,</span> <span class="n">trial</span><span class="p">):</span>
    <span class="kn">import</span><span class="w"> </span><span class="nn">networkx</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">nx</span>
    <span class="n">p</span> <span class="o">=</span> <span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;p&quot;</span><span class="p">]</span>
    <span class="n">rng</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">random</span><span class="o">.</span><span class="n">default_rng</span><span class="p">([[</span><span class="s2">&quot;BA&quot;</span><span class="p">,</span> <span class="s2">&quot;ER&quot;</span><span class="p">,</span> <span class="s2">&quot;WS&quot;</span><span class="p">,</span> <span class="s2">&quot;RG&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">index</span><span class="p">(</span><span class="n">graph</span><span class="p">),</span> <span class="p">[</span><span class="s2">&quot;gauss&quot;</span><span class="p">,</span> <span class="s2">&quot;t3&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">index</span><span class="p">(</span><span class="n">dist</span><span class="p">),</span> <span class="n">n</span><span class="p">,</span> <span class="n">trial</span><span class="p">])</span>
    <span class="n">seed</span> <span class="o">=</span> <span class="nb">int</span><span class="p">(</span><span class="n">rng</span><span class="o">.</span><span class="n">integers</span><span class="p">(</span><span class="mi">1</span> <span class="o">&lt;&lt;</span> <span class="mi">31</span><span class="p">))</span>
    <span class="n">g</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;BA&quot;</span><span class="p">:</span> <span class="k">lambda</span><span class="p">:</span> <span class="n">nx</span><span class="o">.</span><span class="n">barabasi_albert_graph</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="mi">1</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span><span class="p">),</span>
         <span class="s2">&quot;ER&quot;</span><span class="p">:</span> <span class="k">lambda</span><span class="p">:</span> <span class="n">nx</span><span class="o">.</span><span class="n">erdos_renyi_graph</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="mf">0.1</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span><span class="p">),</span>
         <span class="s2">&quot;WS&quot;</span><span class="p">:</span> <span class="k">lambda</span><span class="p">:</span> <span class="n">nx</span><span class="o">.</span><span class="n">watts_strogatz_graph</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="mi">5</span><span class="p">,</span> <span class="mf">0.1</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span><span class="p">),</span>
         <span class="s2">&quot;RG&quot;</span><span class="p">:</span> <span class="k">lambda</span><span class="p">:</span> <span class="n">nx</span><span class="o">.</span><span class="n">random_geometric_graph</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="mf">0.2</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="n">seed</span><span class="p">)}[</span><span class="n">graph</span><span class="p">]()</span>
    <span class="k">for</span> <span class="n">e</span> <span class="ow">in</span> <span class="n">g</span><span class="o">.</span><span class="n">edges</span><span class="p">:</span>
        <span class="n">g</span><span class="o">.</span><span class="n">edges</span><span class="p">[</span><span class="n">e</span><span class="p">][</span><span class="s2">&quot;weight&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">rng</span><span class="o">.</span><span class="n">uniform</span><span class="p">(</span><span class="mi">2</span><span class="p">,</span> <span class="mi">5</span><span class="p">)</span>
    <span class="n">theta</span> <span class="o">=</span> <span class="n">nx</span><span class="o">.</span><span class="n">laplacian_matrix</span><span class="p">(</span><span class="n">g</span><span class="p">)</span><span class="o">.</span><span class="n">toarray</span><span class="p">()</span><span class="o">.</span><span class="n">astype</span><span class="p">(</span><span class="nb">float</span><span class="p">)</span> <span class="o">+</span> <span class="mf">0.1</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">eye</span><span class="p">(</span><span class="n">p</span><span class="p">)</span>
    <span class="n">X</span> <span class="o">=</span> <span class="n">rng</span><span class="o">.</span><span class="n">standard_normal</span><span class="p">((</span><span class="n">n</span><span class="p">,</span> <span class="n">p</span><span class="p">))</span> <span class="o">@</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">cholesky</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">inv</span><span class="p">(</span><span class="n">theta</span><span class="p">))</span><span class="o">.</span><span class="n">T</span>
    <span class="k">if</span> <span class="n">dist</span> <span class="o">==</span> <span class="s2">&quot;t3&quot;</span><span class="p">:</span>
        <span class="n">X</span> <span class="o">=</span> <span class="n">X</span> <span class="o">/</span> <span class="n">np</span><span class="o">.</span><span class="n">sqrt</span><span class="p">(</span><span class="n">rng</span><span class="o">.</span><span class="n">chisquare</span><span class="p">(</span><span class="mi">3</span><span class="p">,</span> <span class="n">size</span><span class="o">=</span><span class="p">(</span><span class="n">n</span><span class="p">,</span> <span class="mi">1</span><span class="p">))</span> <span class="o">/</span> <span class="mi">3</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">X</span><span class="p">,</span> <span class="n">nx</span><span class="o">.</span><span class="n">to_numpy_array</span><span class="p">(</span><span class="n">g</span><span class="p">)</span> <span class="o">&gt;</span> <span class="mi">0</span>


<span class="k">def</span><span class="w"> </span><span class="nf">edge_scores</span><span class="p">(</span><span class="n">P</span><span class="p">,</span> <span class="n">adj</span><span class="p">):</span>
    <span class="n">d</span> <span class="o">=</span> <span class="mi">1</span> <span class="o">/</span> <span class="n">np</span><span class="o">.</span><span class="n">sqrt</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">abs</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">diag</span><span class="p">(</span><span class="n">P</span><span class="p">)))</span>
    <span class="n">iu</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">triu_indices</span><span class="p">(</span><span class="n">P</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">],</span> <span class="mi">1</span><span class="p">)</span>
    <span class="n">s</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">abs</span><span class="p">((</span><span class="n">P</span> <span class="o">*</span> <span class="n">np</span><span class="o">.</span><span class="n">outer</span><span class="p">(</span><span class="n">d</span><span class="p">,</span> <span class="n">d</span><span class="p">))[</span><span class="n">iu</span><span class="p">])</span>
    <span class="n">y</span> <span class="o">=</span> <span class="n">adj</span><span class="p">[</span><span class="n">iu</span><span class="p">]</span>
    <span class="n">order</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">argsort</span><span class="p">(</span><span class="o">-</span><span class="n">s</span><span class="p">)</span>
    <span class="n">ranks</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">empty</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">s</span><span class="p">))</span>
    <span class="n">ranks</span><span class="p">[</span><span class="n">order</span><span class="p">[::</span><span class="o">-</span><span class="mi">1</span><span class="p">]]</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">arange</span><span class="p">(</span><span class="mi">1</span><span class="p">,</span> <span class="nb">len</span><span class="p">(</span><span class="n">s</span><span class="p">)</span> <span class="o">+</span> <span class="mi">1</span><span class="p">)</span>
    <span class="n">npos</span> <span class="o">=</span> <span class="n">y</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span>
    <span class="n">auc</span> <span class="o">=</span> <span class="p">(</span><span class="n">ranks</span><span class="p">[</span><span class="n">y</span><span class="p">]</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span> <span class="o">-</span> <span class="n">npos</span> <span class="o">*</span> <span class="p">(</span><span class="n">npos</span> <span class="o">+</span> <span class="mi">1</span><span class="p">)</span> <span class="o">/</span> <span class="mi">2</span><span class="p">)</span> <span class="o">/</span> <span class="p">(</span><span class="n">npos</span> <span class="o">*</span> <span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">y</span><span class="p">)</span> <span class="o">-</span> <span class="n">npos</span><span class="p">))</span>
    <span class="n">top</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">zeros</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">s</span><span class="p">),</span> <span class="nb">bool</span><span class="p">)</span>
    <span class="n">top</span><span class="p">[</span><span class="n">order</span><span class="p">[:</span><span class="n">npos</span><span class="p">]]</span> <span class="o">=</span> <span class="kc">True</span>
    <span class="k">return</span> <span class="nb">float</span><span class="p">(</span><span class="n">auc</span><span class="p">),</span> <span class="nb">float</span><span class="p">(</span><span class="mi">2</span> <span class="o">*</span> <span class="p">(</span><span class="n">top</span> <span class="o">&amp;</span> <span class="n">y</span><span class="p">)</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span> <span class="o">/</span> <span class="p">(</span><span class="mi">2</span> <span class="o">*</span> <span class="n">npos</span><span class="p">))</span>


<span class="c1"># ── jobs ──────────────────────────────────────────────────────────────────────</span>


<span class="k">def</span><span class="w"> </span><span class="nf">models</span><span class="p">(</span><span class="n">cfg</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;(geometry, nu, k) combinations; nu = inf gives the Gaussian methods.&quot;&quot;&quot;</span>
    <span class="n">out</span> <span class="o">=</span> <span class="p">[(</span><span class="s2">&quot;spd&quot;</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="kc">None</span><span class="p">)</span> <span class="k">for</span> <span class="n">nu</span> <span class="ow">in</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;nus&quot;</span><span class="p">]]</span>
    <span class="n">out</span> <span class="o">+=</span> <span class="p">[(</span><span class="s2">&quot;factor&quot;</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span> <span class="k">for</span> <span class="n">nu</span> <span class="ow">in</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;nus&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">k</span> <span class="ow">in</span> <span class="n">cfg</span><span class="p">[</span><span class="s2">&quot;ranks&quot;</span><span class="p">]]</span>
    <span class="k">return</span> <span class="n">out</span>


<span class="k">def</span><span class="w"> </span><span class="nf">jobs</span><span class="p">(</span><span class="n">kind</span><span class="p">):</span>
    <span class="k">if</span> <span class="n">kind</span> <span class="o">==</span> <span class="s2">&quot;gnss&quot;</span><span class="p">:</span>
        <span class="n">folds</span> <span class="o">=</span> <span class="p">[(</span><span class="n">o</span><span class="p">,</span> <span class="n">i</span><span class="p">)</span> <span class="k">for</span> <span class="n">o</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;outer&quot;</span><span class="p">])</span> <span class="k">for</span> <span class="n">i</span> <span class="ow">in</span> <span class="nb">list</span><span class="p">(</span><span class="nb">range</span><span class="p">(</span><span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;inner&quot;</span><span class="p">]))</span> <span class="o">+</span> <span class="p">[</span><span class="s2">&quot;refit&quot;</span><span class="p">]]</span>
        <span class="k">return</span> <span class="p">[(</span><span class="s2">&quot;gnss&quot;</span><span class="p">,</span> <span class="kc">None</span><span class="p">,</span> <span class="n">o</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span> <span class="k">for</span> <span class="p">(</span><span class="n">o</span><span class="p">,</span> <span class="n">i</span><span class="p">)</span> <span class="ow">in</span> <span class="n">folds</span> <span class="k">for</span> <span class="p">(</span><span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span> <span class="ow">in</span> <span class="n">models</span><span class="p">(</span><span class="n">GNSS</span><span class="p">)]</span>
    <span class="n">data</span> <span class="o">=</span> <span class="n">itertools</span><span class="o">.</span><span class="n">product</span><span class="p">(</span><span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;graphs&quot;</span><span class="p">],</span> <span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;dists&quot;</span><span class="p">],</span> <span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;ns&quot;</span><span class="p">],</span> <span class="nb">range</span><span class="p">(</span><span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;trials&quot;</span><span class="p">]))</span>
    <span class="n">folds</span> <span class="o">=</span> <span class="nb">list</span><span class="p">(</span><span class="nb">range</span><span class="p">(</span><span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;inner&quot;</span><span class="p">]))</span> <span class="o">+</span> <span class="p">[</span><span class="s2">&quot;refit&quot;</span><span class="p">]</span>
    <span class="k">return</span> <span class="p">[(</span><span class="s2">&quot;synth&quot;</span><span class="p">,</span> <span class="n">d</span><span class="p">,</span> <span class="kc">None</span><span class="p">,</span> <span class="n">f</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span> <span class="k">for</span> <span class="n">d</span> <span class="ow">in</span> <span class="n">data</span> <span class="k">for</span> <span class="n">f</span> <span class="ow">in</span> <span class="n">folds</span> <span class="k">for</span> <span class="p">(</span><span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span> <span class="ow">in</span> <span class="n">models</span><span class="p">(</span><span class="n">SYNTH</span><span class="p">)]</span>


<span class="k">def</span><span class="w"> </span><span class="nf">job_id</span><span class="p">(</span><span class="n">job</span><span class="p">):</span>
    <span class="n">kind</span><span class="p">,</span> <span class="n">d</span><span class="p">,</span> <span class="n">o</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span> <span class="o">=</span> <span class="n">job</span>
    <span class="n">ds</span> <span class="o">=</span> <span class="s2">&quot;gnss&quot;</span> <span class="k">if</span> <span class="n">kind</span> <span class="o">==</span> <span class="s2">&quot;gnss&quot;</span> <span class="k">else</span> <span class="s2">&quot;_&quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="nb">map</span><span class="p">(</span><span class="nb">str</span><span class="p">,</span> <span class="n">d</span><span class="p">))</span>
    <span class="k">return</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">kind</span><span class="si">}</span><span class="s2">__</span><span class="si">{</span><span class="n">ds</span><span class="si">}</span><span class="s2">__o</span><span class="si">{</span><span class="n">o</span><span class="si">}</span><span class="s2">__f</span><span class="si">{</span><span class="n">i</span><span class="si">}</span><span class="s2">__</span><span class="si">{</span><span class="n">g</span><span class="si">}</span><span class="s2">__nu</span><span class="si">{</span><span class="n">nu</span><span class="si">}</span><span class="s2">__k</span><span class="si">{</span><span class="n">k</span><span class="si">}</span><span class="s2">&quot;</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_starts</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">n_starts</span><span class="p">,</span> <span class="n">seed</span><span class="o">=</span><span class="mi">0</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;PCA start first, then random L ~ N(0, 1/k); d = 1 throughout.&quot;&quot;&quot;</span>
    <span class="n">p</span> <span class="o">=</span> <span class="n">Xtr</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">1</span><span class="p">]</span>
    <span class="n">vectors</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">eigh</span><span class="p">(</span><span class="n">Xtr</span><span class="o">.</span><span class="n">T</span> <span class="o">@</span> <span class="n">Xtr</span> <span class="o">/</span> <span class="n">Xtr</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">])[</span><span class="mi">1</span><span class="p">]</span>
    <span class="n">rng</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">random</span><span class="o">.</span><span class="n">default_rng</span><span class="p">(</span><span class="n">seed</span><span class="p">)</span>
    <span class="n">out</span> <span class="o">=</span> <span class="p">[[</span><span class="n">vectors</span><span class="p">[:,</span> <span class="n">p</span> <span class="o">-</span> <span class="n">k</span><span class="p">:]</span><span class="o">.</span><span class="n">copy</span><span class="p">(),</span> <span class="n">np</span><span class="o">.</span><span class="n">ones</span><span class="p">(</span><span class="n">p</span><span class="p">)]]</span>
    <span class="n">out</span> <span class="o">+=</span> <span class="p">[[</span><span class="n">rng</span><span class="o">.</span><span class="n">standard_normal</span><span class="p">((</span><span class="n">p</span><span class="p">,</span> <span class="n">k</span><span class="p">))</span> <span class="o">/</span> <span class="n">np</span><span class="o">.</span><span class="n">sqrt</span><span class="p">(</span><span class="n">k</span><span class="p">),</span> <span class="n">np</span><span class="o">.</span><span class="n">ones</span><span class="p">(</span><span class="n">p</span><span class="p">)]</span> <span class="k">for</span> <span class="n">_</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="n">n_starts</span> <span class="o">-</span> <span class="mi">1</span><span class="p">)]</span>
    <span class="k">return</span> <span class="n">out</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_path_from</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">x</span><span class="p">):</span>
    <span class="n">res</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="k">for</span> <span class="n">lam</span> <span class="ow">in</span> <span class="n">LAMBDAS</span><span class="p">:</span>
        <span class="n">o</span> <span class="o">=</span> <span class="n">learn_graph</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="n">geometry</span><span class="o">=</span><span class="n">geometry</span><span class="p">,</span> <span class="n">rank</span><span class="o">=</span><span class="n">k</span><span class="p">,</span> <span class="n">df</span><span class="o">=</span><span class="n">nu</span><span class="p">,</span> <span class="n">lambdas</span><span class="o">=</span><span class="p">[</span><span class="n">lam</span><span class="p">],</span> <span class="n">eps</span><span class="o">=</span><span class="n">EPS</span><span class="p">,</span>
                        <span class="n">max_iterations</span><span class="o">=</span><span class="n">MAX_IT</span><span class="p">,</span> <span class="n">grad_tol</span><span class="o">=</span><span class="n">GRAD_TOL</span><span class="p">,</span> <span class="n">init</span><span class="o">=</span><span class="n">x</span><span class="p">)</span>
        <span class="n">x</span> <span class="o">=</span> <span class="n">o</span><span class="p">[</span><span class="s2">&quot;point&quot;</span><span class="p">]</span>
        <span class="n">h</span> <span class="o">=</span> <span class="n">o</span><span class="p">[</span><span class="s2">&quot;histories&quot;</span><span class="p">][</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span>
        <span class="n">res</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="nb">dict</span><span class="p">(</span><span class="n">lam</span><span class="o">=</span><span class="n">lam</span><span class="p">,</span> <span class="n">sigma</span><span class="o">=</span><span class="n">o</span><span class="p">[</span><span class="s2">&quot;covariance&quot;</span><span class="p">],</span> <span class="n">precision</span><span class="o">=</span><span class="n">o</span><span class="p">[</span><span class="s2">&quot;precision&quot;</span><span class="p">],</span> <span class="n">cost</span><span class="o">=</span><span class="n">h</span><span class="p">[</span><span class="s2">&quot;cost&quot;</span><span class="p">][</span><span class="o">-</span><span class="mi">1</span><span class="p">],</span>
                        <span class="n">grad</span><span class="o">=</span><span class="n">h</span><span class="p">[</span><span class="s2">&quot;final_grad_norm&quot;</span><span class="p">],</span> <span class="n">reason</span><span class="o">=</span><span class="n">h</span><span class="p">[</span><span class="s2">&quot;reason&quot;</span><span class="p">],</span> <span class="n">iterations</span><span class="o">=</span><span class="n">h</span><span class="p">[</span><span class="s2">&quot;iterations&quot;</span><span class="p">]))</span>
    <span class="k">return</span> <span class="n">res</span>


<span class="k">def</span><span class="w"> </span><span class="nf">fit_path</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">):</span>
    <span class="k">if</span> <span class="n">geometry</span> <span class="o">==</span> <span class="s2">&quot;spd&quot;</span><span class="p">:</span>
        <span class="k">return</span> <span class="n">_path_from</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="s2">&quot;spd&quot;</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="kc">None</span><span class="p">,</span> <span class="kc">None</span><span class="p">)</span>
    <span class="n">n_starts</span> <span class="o">=</span> <span class="n">N_STARTS</span> <span class="k">if</span> <span class="n">k</span> <span class="o">&gt;=</span> <span class="n">MULTI_START_MIN_RANK</span> <span class="k">else</span> <span class="mi">1</span>
    <span class="n">paths</span> <span class="o">=</span> <span class="p">[</span><span class="n">_path_from</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="s2">&quot;lowrank&quot;</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">x0</span><span class="p">)</span> <span class="k">for</span> <span class="n">x0</span> <span class="ow">in</span> <span class="n">_starts</span><span class="p">(</span><span class="n">Xtr</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">n_starts</span><span class="p">)]</span>
    <span class="n">res</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="k">for</span> <span class="n">j</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">LAMBDAS</span><span class="p">)):</span>
        <span class="n">costs</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">array</span><span class="p">([</span><span class="n">pth</span><span class="p">[</span><span class="n">j</span><span class="p">][</span><span class="s2">&quot;cost&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">pth</span> <span class="ow">in</span> <span class="n">paths</span><span class="p">])</span>
        <span class="n">r</span> <span class="o">=</span> <span class="nb">dict</span><span class="p">(</span><span class="n">paths</span><span class="p">[</span><span class="nb">int</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">argmin</span><span class="p">(</span><span class="n">costs</span><span class="p">))][</span><span class="n">j</span><span class="p">])</span>
        <span class="n">r</span><span class="o">.</span><span class="n">update</span><span class="p">(</span><span class="n">start</span><span class="o">=</span><span class="nb">int</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">argmin</span><span class="p">(</span><span class="n">costs</span><span class="p">)),</span> <span class="n">start_costs</span><span class="o">=</span><span class="n">costs</span><span class="p">)</span>
        <span class="n">res</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="n">r</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">res</span>


<span class="k">def</span><span class="w"> </span><span class="nf">run_job</span><span class="p">(</span><span class="n">job</span><span class="p">,</span> <span class="n">out_dir</span><span class="p">):</span>
    <span class="n">path</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="n">out_dir</span><span class="p">)</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">job_id</span><span class="p">(</span><span class="n">job</span><span class="p">)</span><span class="si">}</span><span class="s2">.pkl&quot;</span>
    <span class="k">if</span> <span class="n">path</span><span class="o">.</span><span class="n">exists</span><span class="p">():</span>
        <span class="k">return</span> <span class="n">job_id</span><span class="p">(</span><span class="n">job</span><span class="p">),</span> <span class="s2">&quot;skip&quot;</span><span class="p">,</span> <span class="mf">0.0</span>
    <span class="n">t0</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">time</span><span class="p">()</span>
    <span class="n">kind</span><span class="p">,</span> <span class="n">d</span><span class="p">,</span> <span class="n">o</span><span class="p">,</span> <span class="n">i</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span> <span class="o">=</span> <span class="n">job</span>
    <span class="n">rec</span> <span class="o">=</span> <span class="nb">dict</span><span class="p">(</span><span class="n">job</span><span class="o">=</span><span class="n">job</span><span class="p">,</span> <span class="n">lambdas</span><span class="o">=</span><span class="n">LAMBDAS</span><span class="p">)</span>
    <span class="k">if</span> <span class="n">kind</span> <span class="o">==</span> <span class="s2">&quot;gnss&quot;</span><span class="p">:</span>
        <span class="n">inc</span><span class="p">,</span> <span class="n">stations</span> <span class="o">=</span> <span class="n">gnss_increments</span><span class="p">()</span>
        <span class="n">idx</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">arange</span><span class="p">(</span><span class="n">inc</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">])</span>
        <span class="n">train</span><span class="p">,</span> <span class="n">test</span> <span class="o">=</span> <span class="n">blocked_folds</span><span class="p">(</span><span class="n">idx</span><span class="p">,</span> <span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;outer&quot;</span><span class="p">],</span> <span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;gap&quot;</span><span class="p">])[</span><span class="n">o</span><span class="p">]</span>
        <span class="k">if</span> <span class="n">i</span> <span class="o">!=</span> <span class="s2">&quot;refit&quot;</span><span class="p">:</span>
            <span class="n">train</span><span class="p">,</span> <span class="n">test</span> <span class="o">=</span> <span class="n">blocked_folds</span><span class="p">(</span><span class="n">train</span><span class="p">,</span> <span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;inner&quot;</span><span class="p">],</span> <span class="n">GNSS</span><span class="p">[</span><span class="s2">&quot;gap&quot;</span><span class="p">])[</span><span class="n">i</span><span class="p">]</span>
        <span class="n">tr</span><span class="p">,</span> <span class="n">te</span> <span class="o">=</span> <span class="n">standardise</span><span class="p">(</span><span class="n">inc</span><span class="p">[</span><span class="n">train</span><span class="p">],</span> <span class="n">inc</span><span class="p">[</span><span class="n">test</span><span class="p">])</span>
        <span class="n">tr</span> <span class="o">=</span> <span class="n">tr</span><span class="p">[</span><span class="o">~</span><span class="n">np</span><span class="o">.</span><span class="n">isnan</span><span class="p">(</span><span class="n">tr</span><span class="p">)</span><span class="o">.</span><span class="n">any</span><span class="p">(</span><span class="n">axis</span><span class="o">=</span><span class="mi">1</span><span class="p">)]</span>
        <span class="n">path_res</span> <span class="o">=</span> <span class="n">fit_path</span><span class="p">(</span><span class="n">tr</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">path_res</span><span class="p">:</span>
            <span class="n">ll</span> <span class="o">=</span> <span class="n">logpdf_marginal</span><span class="p">(</span><span class="n">te</span><span class="p">,</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;sigma&quot;</span><span class="p">],</span> <span class="n">nu</span><span class="p">)</span>
            <span class="n">r</span><span class="p">[</span><span class="s2">&quot;score_mean&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="nb">float</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">nanmean</span><span class="p">(</span><span class="n">ll</span><span class="p">))</span>
            <span class="k">if</span> <span class="n">i</span> <span class="o">==</span> <span class="s2">&quot;refit&quot;</span><span class="p">:</span>
                <span class="n">r</span><span class="p">[</span><span class="s2">&quot;loglik&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">ll</span>
            <span class="k">else</span><span class="p">:</span>
                <span class="k">del</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;precision&quot;</span><span class="p">]</span>
            <span class="k">del</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;sigma&quot;</span><span class="p">]</span>
        <span class="n">rec</span><span class="o">.</span><span class="n">update</span><span class="p">(</span><span class="n">stations</span><span class="o">=</span><span class="n">stations</span><span class="p">,</span> <span class="n">test_index</span><span class="o">=</span><span class="n">test</span><span class="p">,</span> <span class="n">path</span><span class="o">=</span><span class="n">path_res</span><span class="p">)</span>
    <span class="k">else</span><span class="p">:</span>
        <span class="n">X</span><span class="p">,</span> <span class="n">adj</span> <span class="o">=</span> <span class="n">synth_dataset</span><span class="p">(</span><span class="o">*</span><span class="n">d</span><span class="p">)</span>
        <span class="n">n</span> <span class="o">=</span> <span class="n">X</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">0</span><span class="p">]</span>
        <span class="k">if</span> <span class="n">i</span> <span class="o">==</span> <span class="s2">&quot;refit&quot;</span><span class="p">:</span>
            <span class="n">tr</span><span class="p">,</span> <span class="n">te</span> <span class="o">=</span> <span class="n">X</span><span class="p">,</span> <span class="kc">None</span>
        <span class="k">else</span><span class="p">:</span>
            <span class="n">perm</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">random</span><span class="o">.</span><span class="n">default_rng</span><span class="p">(</span><span class="mi">1234</span><span class="p">)</span><span class="o">.</span><span class="n">permutation</span><span class="p">(</span><span class="n">n</span><span class="p">)</span>
            <span class="n">val</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">sort</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">array_split</span><span class="p">(</span><span class="n">perm</span><span class="p">,</span> <span class="n">SYNTH</span><span class="p">[</span><span class="s2">&quot;inner&quot;</span><span class="p">])[</span><span class="n">i</span><span class="p">])</span>
            <span class="n">tr</span><span class="p">,</span> <span class="n">te</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">delete</span><span class="p">(</span><span class="n">X</span><span class="p">,</span> <span class="n">val</span><span class="p">,</span> <span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">),</span> <span class="n">X</span><span class="p">[</span><span class="n">val</span><span class="p">]</span>
        <span class="n">mu</span> <span class="o">=</span> <span class="n">tr</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">axis</span><span class="o">=</span><span class="mi">0</span><span class="p">)</span>
        <span class="n">tr</span> <span class="o">=</span> <span class="n">tr</span> <span class="o">-</span> <span class="n">mu</span>
        <span class="n">te</span> <span class="o">=</span> <span class="kc">None</span> <span class="k">if</span> <span class="n">te</span> <span class="ow">is</span> <span class="kc">None</span> <span class="k">else</span> <span class="n">te</span> <span class="o">-</span> <span class="n">mu</span>
        <span class="n">path_res</span> <span class="o">=</span> <span class="n">fit_path</span><span class="p">(</span><span class="n">tr</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">nu</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">path_res</span><span class="p">:</span>
            <span class="k">if</span> <span class="n">te</span> <span class="ow">is</span> <span class="kc">None</span><span class="p">:</span>
                <span class="n">r</span><span class="p">[</span><span class="s2">&quot;auc&quot;</span><span class="p">],</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;f1&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">edge_scores</span><span class="p">(</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;precision&quot;</span><span class="p">],</span> <span class="n">adj</span><span class="p">)</span>
            <span class="k">else</span><span class="p">:</span>
                <span class="n">r</span><span class="p">[</span><span class="s2">&quot;score_mean&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="nb">float</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">mean</span><span class="p">(</span><span class="n">logpdf_marginal</span><span class="p">(</span><span class="n">te</span><span class="p">,</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;sigma&quot;</span><span class="p">],</span> <span class="n">nu</span><span class="p">)))</span>
                <span class="k">del</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;precision&quot;</span><span class="p">]</span>
            <span class="k">del</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;sigma&quot;</span><span class="p">]</span>
        <span class="n">rec</span><span class="p">[</span><span class="s2">&quot;path&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">path_res</span>
    <span class="n">rec</span><span class="p">[</span><span class="s2">&quot;seconds&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">time</span><span class="p">()</span> <span class="o">-</span> <span class="n">t0</span>
    <span class="n">tmp</span> <span class="o">=</span> <span class="n">path</span><span class="o">.</span><span class="n">with_suffix</span><span class="p">(</span><span class="s2">&quot;.tmp&quot;</span><span class="p">)</span>
    <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">tmp</span><span class="p">,</span> <span class="s2">&quot;wb&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
        <span class="n">pickle</span><span class="o">.</span><span class="n">dump</span><span class="p">(</span><span class="n">rec</span><span class="p">,</span> <span class="n">f</span><span class="p">)</span>
    <span class="n">os</span><span class="o">.</span><span class="n">replace</span><span class="p">(</span><span class="n">tmp</span><span class="p">,</span> <span class="n">path</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">job_id</span><span class="p">(</span><span class="n">job</span><span class="p">),</span> <span class="s2">&quot;done&quot;</span><span class="p">,</span> <span class="n">rec</span><span class="p">[</span><span class="s2">&quot;seconds&quot;</span><span class="p">]</span>


<span class="k">def</span><span class="w"> </span><span class="nf">_worker</span><span class="p">(</span><span class="n">args</span><span class="p">):</span>
    <span class="k">return</span> <span class="n">run_job</span><span class="p">(</span><span class="o">*</span><span class="n">args</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">main</span><span class="p">():</span>
    <span class="n">ap</span> <span class="o">=</span> <span class="n">argparse</span><span class="o">.</span><span class="n">ArgumentParser</span><span class="p">()</span>
    <span class="n">ap</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;action&quot;</span><span class="p">,</span> <span class="n">choices</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;list&quot;</span><span class="p">,</span> <span class="s2">&quot;run&quot;</span><span class="p">])</span>
    <span class="n">ap</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;kind&quot;</span><span class="p">,</span> <span class="n">choices</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;gnss&quot;</span><span class="p">,</span> <span class="s2">&quot;synth&quot;</span><span class="p">])</span>
    <span class="n">ap</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;out&quot;</span><span class="p">,</span> <span class="n">nargs</span><span class="o">=</span><span class="s2">&quot;?&quot;</span><span class="p">)</span>
    <span class="n">ap</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--workers&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">1</span><span class="p">)</span>
    <span class="n">ap</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--limit&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">)</span>
    <span class="n">ap</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--shard&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;0/1&quot;</span><span class="p">)</span>
    <span class="n">a</span> <span class="o">=</span> <span class="n">ap</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>
    <span class="n">js</span> <span class="o">=</span> <span class="n">jobs</span><span class="p">(</span><span class="n">a</span><span class="o">.</span><span class="n">kind</span><span class="p">)</span>
    <span class="n">s</span><span class="p">,</span> <span class="n">m</span> <span class="o">=</span> <span class="nb">map</span><span class="p">(</span><span class="nb">int</span><span class="p">,</span> <span class="n">a</span><span class="o">.</span><span class="n">shard</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;/&quot;</span><span class="p">))</span>
    <span class="n">js</span> <span class="o">=</span> <span class="n">js</span><span class="p">[</span><span class="n">s</span><span class="p">::</span><span class="n">m</span><span class="p">]</span>
    <span class="k">if</span> <span class="n">a</span><span class="o">.</span><span class="n">limit</span><span class="p">:</span>
        <span class="n">js</span> <span class="o">=</span> <span class="n">js</span><span class="p">[:</span> <span class="n">a</span><span class="o">.</span><span class="n">limit</span><span class="p">]</span>
    <span class="k">if</span> <span class="n">a</span><span class="o">.</span><span class="n">action</span> <span class="o">==</span> <span class="s2">&quot;list&quot;</span><span class="p">:</span>
        <span class="nb">print</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">js</span><span class="p">),</span> <span class="s2">&quot;jobs&quot;</span><span class="p">)</span>
        <span class="k">return</span>
    <span class="n">Path</span><span class="p">(</span><span class="n">a</span><span class="o">.</span><span class="n">out</span><span class="p">)</span><span class="o">.</span><span class="n">mkdir</span><span class="p">(</span><span class="n">parents</span><span class="o">=</span><span class="kc">True</span><span class="p">,</span> <span class="n">exist_ok</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="kn">from</span><span class="w"> </span><span class="nn">multiprocessing</span><span class="w"> </span><span class="kn">import</span> <span class="n">Pool</span>
    <span class="n">t0</span> <span class="o">=</span> <span class="n">time</span><span class="o">.</span><span class="n">time</span><span class="p">()</span>
    <span class="k">with</span> <span class="n">Pool</span><span class="p">(</span><span class="n">a</span><span class="o">.</span><span class="n">workers</span><span class="p">)</span> <span class="k">as</span> <span class="n">pool</span><span class="p">:</span>
        <span class="k">for</span> <span class="n">n_done</span><span class="p">,</span> <span class="p">(</span><span class="n">jid</span><span class="p">,</span> <span class="n">status</span><span class="p">,</span> <span class="n">sec</span><span class="p">)</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">pool</span><span class="o">.</span><span class="n">imap_unordered</span><span class="p">(</span><span class="n">_worker</span><span class="p">,</span> <span class="p">[(</span><span class="n">j</span><span class="p">,</span> <span class="n">a</span><span class="o">.</span><span class="n">out</span><span class="p">)</span> <span class="k">for</span> <span class="n">j</span> <span class="ow">in</span> <span class="n">js</span><span class="p">]),</span> <span class="mi">1</span><span class="p">):</span>
            <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">n_done</span><span class="si">}</span><span class="s2">/</span><span class="si">{</span><span class="nb">len</span><span class="p">(</span><span class="n">js</span><span class="p">)</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">status</span><span class="si">}</span><span class="s2"> </span><span class="si">{</span><span class="n">sec</span><span class="si">:</span><span class="s2">6.1f</span><span class="si">}</span><span class="s2">s </span><span class="si">{</span><span class="n">time</span><span class="o">.</span><span class="n">time</span><span class="p">()</span><span class="w"> </span><span class="o">-</span><span class="w"> </span><span class="n">t0</span><span class="si">:</span><span class="s2">7.0f</span><span class="si">}</span><span class="s2">s </span><span class="si">{</span><span class="n">jid</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">flush</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">sys</span><span class="o">.</span><span class="n">exit</span><span class="p">(</span><span class="n">main</span><span class="p">())</span>
</pre></div>

</div>
</details>

## Parameters

<div class="params">
<div class="param">
<div class="param-head">
<span class="param-flag">action</span>
</div>
<p class="param-choices">choices: list, run</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">kind</span>
</div>
<p class="param-choices">choices: gnss, synth</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">out</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--workers</span><span class="param-type">int</span><span class="param-default">default <b>1</b></span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--limit</span><span class="param-type">int</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--shard</span><span class="param-default">default <b>0/1</b></span>
</div>

</div>
</div>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/learning_graph_factor.gnss.json" data-title="learning_graph_factor — gnss"></div>
<details class="exp-params" open>
<summary>commands · protocole-ecml (4)</summary>
<div class="exp-log-text"># commit 55da3c8
uv run python 3-learning/graph_factor/protocol.py run gnss &lt;out&gt;/gnss --workers 24
uv run python 3-learning/graph_factor/protocol.py run synth &lt;out&gt;/synth --workers 24
# commit 30b5606
uv run python 3-learning/graph_factor/aggregate.py gnss &lt;out&gt;/gnss &lt;tables&gt;
uv run python 3-learning/graph_factor/aggregate.py synth &lt;out&gt;/synth &lt;tables&gt;</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/learning_graph_factor.graphes-valides.json" data-title="learning_graph_factor — graphes-valides"></div>
<details class="exp-params" open>
<summary>commands · graphes-valides (2)</summary>
<div class="exp-log-text"># commit 55da3c8
uv run python 3-learning/graph_factor/protocol.py run gnss &lt;out&gt;/gnss --workers 24
# commit 9fabcb1
uv run python 3-learning/graph_factor/gnss_graphs.py &lt;out&gt;/gnss &lt;tables&gt;</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/learning_graph_factor.synth.json" data-title="learning_graph_factor — synth"></div>
<details class="exp-params" open>
<summary>commands · protocole-ecml (4)</summary>
<div class="exp-log-text"># commit 55da3c8
uv run python 3-learning/graph_factor/protocol.py run gnss &lt;out&gt;/gnss --workers 24
uv run python 3-learning/graph_factor/protocol.py run synth &lt;out&gt;/synth --workers 24
# commit 30b5606
uv run python 3-learning/graph_factor/aggregate.py gnss &lt;out&gt;/gnss &lt;tables&gt;
uv run python 3-learning/graph_factor/aggregate.py synth &lt;out&gt;/synth &lt;tables&gt;</div>
</details>
</div>

## Protocol

Ce protocole a été fixé le 11 décembre 2026, avant les calculs. Les
modifications apportées ensuite sont décrites et datées dans la dernière
section.

### Questions

1. La vraisemblance elliptique (loi t) décrit-elle mieux les données que la
      vraisemblance gaussienne, et retrouve-t-elle mieux le graphe ?
2. La contrainte factorielle Σ = U S Uᵀ + diag(d), de rang k, apporte-t-elle un
      gain lorsque la pénalité λ est choisie par validation croisée ?

### Méthodes comparées

| Méthode | Vraisemblance | Contrainte sur Σ |
|---|---|---|
| GGM | gaussienne | aucune |
| EGM | loi t | aucune |
| GGFM | gaussienne | factorielle, rang k |
| EGFM | loi t | factorielle, rang k |

Les quatre méthodes minimisent la log-vraisemblance négative pénalisée de
l'article ECML 2023, avec un lissage ε = 10⁻³ de la valeur absolue. Les solutions sont
calculées le long d'un chemin en λ croissant, chaque problème étant initialisé
par la solution du précédent.

### Règles communes

**Grilles d'hyperparamètres.** Pour un jeu de données, toutes les méthodes
partagent les mêmes grilles.

| Hyperparamètre | Données GNSS | Données synthétiques |
|---|---|---|
| λ | 0 et 7 valeurs géométriques de 10⁻³ à 0,3 | identique |
| ν (EGM, EGFM) | 30, 10, 5, 3 | 10, 3 |
| k (GGFM, EGFM) | 1, 2, 3, 4, 6, 8, 12, 16 | 5, 10, 20 |

Les grilles des données synthétiques sont réduites pour limiter le coût de
calcul. Les rangs 12 et 16 des données GNSS ont été ajoutés après un premier
passage (voir « Modifications du protocole »).

**Sélection.** La validation croisée est imbriquée. Pour chaque méthode et
chaque bloc externe, on retient les hyperparamètres qui maximisent la
log-vraisemblance moyenne de validation sur les blocs internes. Le modèle est
ensuite réestimé sur tout l'ensemble d'apprentissage externe, puis évalué sur le
bloc de test, qui n'intervient jamais dans le choix.

**Score.** Les densités sont normalisées, constantes comprises : N(0, Σ) dans le
cas gaussien, t_ν(0, Σ) dans le cas elliptique. Les deux familles sont ainsi
comparables.

**Convergence.** Chaque problème est résolu jusqu'à une norme de gradient de
10⁻⁶, avec au plus 20 000 itérations. Cette limite a été fixée après un essai de
temps de calcul, avant tout résultat. La norme finale est enregistrée, et les
ajustements qui restent au-dessus de 10⁻³ sont comptés et signalés.

**Incertitude.** On donne la moyenne et l'écart type sur les blocs externes, ou
sur les tirages pour les données synthétiques. Les méthodes sont comparées par
différences appariées, bloc par bloc ou tirage par tirage. Les valeurs
individuelles sont conservées.

### Données GNSS du Piton de la Fournaise

- **Variable.** Incrément journalier d'altitude x_t − x_{t−1}, défini lorsque les
    deux jours sont observés. Les positions elles-mêmes ont une autocorrélation de
    0,997 à un jour et ne peuvent pas être traitées comme des tirages indépendants.
- **Stations.** Les stations auxquelles il manque plus de 20 % des incréments sont
    exclues. Les valeurs manquantes ne sont pas imputées.
- **Découpage.** Cinq blocs externes contigus dans le temps, et quatre blocs
    internes construits de la même façon. Dix jours sont retirés de l'apprentissage
    de part et d'autre de chaque bloc évalué, car les incréments ont une
    autocorrélation de −0,29 à un jour.
- **Estimation.** Elle porte sur les jours complets de l'apprentissage. Le centrage
    et l'échelle de chaque station sont calculés sur ces jours, puis appliqués au
    test.
- **Score de test.** Densité marginale des stations observées chaque jour, obtenue
    en restreignant Σ à ces stations, ce qui est exact pour les deux familles.
- **Analyse secondaire.** Le score est recalculé en séparant les jours dont la
    norme de l'incrément dépasse le quantile à 99 % de l'apprentissage.
- **Stabilité du graphe.** Indice de Jaccard moyen, entre blocs externes, des 2p
    arêtes de plus forte corrélation partielle en valeur absolue.

### Données synthétiques

- **Graphes.** Barabási-Albert (BA), Erdős-Rényi (ER, probabilité 0,1),
    Watts-Strogatz (WS, 5 voisins, probabilité 0,1) et géométrique aléatoire (RG,
    rayon 0,2), sur p = 50 nœuds, comme dans le supplément de l'article.
- **Matrice de précision.** Θ = L + 0,1 I, où L est le laplacien du graphe, avec des
    poids uniformes entre 2 et 5.
- **Tirages.** Loi gaussienne ou loi t à 3 degrés de liberté, de matrice d'échelle
    Θ⁻¹, avec n = 105 ou 500 observations et dix tirages par configuration.
- **Sélection.** Validation croisée à quatre blocs aléatoires, les observations
    étant indépendantes.
- **Scores.** Aire sous la courbe ROC du classement des corrélations partielles en
    valeur absolue, et F1 des |E| plus fortes, par rapport au graphe vrai. Le résultat
    principal est donné au λ choisi par validation croisée. Le score au meilleur λ
    connaissant le graphe vrai est donné à titre de borne optimiste.

### Données animals

Ces données sont binaires et leurs observations ne sont pas des tirages
indépendants, si bien qu'aucun critère de vraisemblance ne s'y applique. Elles ne
font l'objet que d'une description des graphes obtenus, sans conclusion sur
l'intérêt des modèles.

### Modifications du protocole

Les deux modifications suivantes datent du 11 décembre 2026. Elles font suite à un
premier passage, complet sur les données GNSS et interrompu après 1 343 des 9 600
ajustements synthétiques. Tous les calculs ont ensuite été repris avec le protocole
modifié.

1. **Résolution des modèles factoriels.** Pour k ≥ 10, le coût a plusieurs minima
      locaux : sur un graphe RG avec la loi t et n = 105, seize points de départ
      conduisent à six à huit minima distincts, de F1 compris entre 0,71 et 0,85. Le
      gradient conjugué sur la variété quotient n'atteignait pas non plus la tolérance
      en 20 000 itérations. Le même coût est désormais minimisé par L-BFGS avec la
      paramétrisation Σ = L Lᵀ + diag(eˢ). Pour k ≥ 10, le chemin en λ est calculé
      depuis cinq points de départ (une analyse en composantes principales et quatre
      tirages aléatoires), et on garde pour chaque λ la solution de plus faible coût
      d'apprentissage. Ce choix n'utilise ni la validation ni le test.
2. **Rangs 12 et 16 sur les données GNSS.** Lors du premier passage, EGFM retenait
      k = 8, la plus grande valeur de la grille, dans les cinq blocs. La grille a donc
      été étendue après l'observation de ce choix.

## Config

`3-learning/experiments/learning_graph_factor.yaml`

<a class="back-link" href="../../chapters/3-learning/">← All experiments in 3 · Learning</a>
