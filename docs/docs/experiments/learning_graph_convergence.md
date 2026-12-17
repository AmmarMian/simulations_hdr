<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/3-learning/">3 · Learning</a>
<span class="sep">/</span>
<span class="here">learning_graph_convergence</span>
</nav>

# learning_graph_convergence

Did the published ECML23 optimiser converge? Cost and gradient norm along the published run (ahippert/graphfactormodel at c9489d3, vendored pymanopt), then along a continuation on the same cost with hdrlib, against the best value found by an eps-homotopy

**Tags:** `learning`  `graphs`  `reproduction`

## Run

```sh
uv run python 3-learning/graph_factor/convergence/main.py --storage_path <dir>
```

<span class="marginnote">
  <span class="mn-label">Run · convergence-ecml</span>
  <code>--reference graphfactormodel@c9489d3</code><br>
  <code>--max-iterations 20000</code><br>
  <code>--homotopy 0.001 1e-05 1e-07 1e-09 1e-12</code><br>
  <code>--edge-tol 0.01</code><br>
  <code>--backend numpy</code><br>
  <span class="mn-date">bda2919 · 2026-12-17</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · graphes-animals-converges</span>
  <code>2 commands, listed below</code><br>
  <span class="mn-date">a58f97a · 2026-12-15</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · graphes-animals</span>
  <code>1 command, listed below</code><br>
  <span class="mn-date">a58f97a · 2026-12-15</span>
</span>


<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/3-learning/graph_factor/convergence/main.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">300 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">3-learning/graph_factor/convergence/main.py</p>
<div class="highlight"><pre><span></span><span class="sd">&quot;&quot;&quot;Did the ECML23 optimiser converge? Loss along the published run, then beyond it.</span>

<span class="sd">For each of the eight configurations of the article (animals and GNSS, times</span>
<span class="sd">GGM, EGM, GGFM, EGFM, with their published hyperparameters), this experiment</span>

<span class="sd">1. runs the published code itself (repository ``ahippert/graphfactormodel`` at</span>
<span class="sd">   commit c9489d3, with the pymanopt copy vendored in that commit) and records</span>
<span class="sd">   the cost and the Riemannian gradient norm at every iteration, and why the</span>
<span class="sd">   solver stopped (``reference_run.py``, in its own pinned environment);</span>
<span class="sd">2. restarts from the point where it stopped, on **the same cost** (same data,</span>
<span class="sd">   same df, same lambda, same eps = 1e-12), with the conjugate gradient of</span>
<span class="sd">   hdrlib (corrected horizontal projection for the factor model), and records</span>
<span class="sd">   how much further the cost goes down;</span>
<span class="sd">3. computes a best known value of that cost by an eps-homotopy (eps = 1e-3,</span>
<span class="sd">   1e-5, ..., 1e-12, each stage warm-started from the previous one), the only</span>
<span class="sd">   way to get a converged run on a penalty that is non-smooth in practice.</span>

<span class="sd">If the published run had converged, step 2 would not move and step 3 would</span>
<span class="sd">not find anything lower. Outputs (in ``--storage_path``):</span>

<span class="sd">- ``reference.npz``, ``reference_stdout.txt``: raw output of step 1;</span>
<span class="sd">- ``trajectories.npz``: every recorded cost and gradient norm;</span>
<span class="sd">- ``&lt;data&gt;_&lt;method&gt;.dat``: one table per configuration for pgfplots</span>
<span class="sd">  (iteration, cost minus best known value, gradient norm, phase: 0 published</span>
<span class="sd">  run, 1 continuation on the exact cost);</span>
<span class="sd">- ``&lt;data&gt;_&lt;method&gt;_homotopy.dat``: the published end point, then one row per</span>
<span class="sd">  homotopy stage (cumulative iteration, exact cost minus best known value,</span>
<span class="sd">  final gradient norm of the stage&#39;s smoothed problem, its eps);</span>
<span class="sd">- ``summary.tsv``: one row per configuration (iterations, stopping reasons,</span>
<span class="sd">  costs, gap, gradient norms, number of edges at each end point, and the</span>
<span class="sd">  graph as the article builds it -- edges, modularity -- next to the</span>
<span class="sd">  modularity printed in the article);</span>
<span class="sd">- ``communities.json``: communities (label propagation, as in the benchmark</span>
<span class="sd">  scripts) of the graph at the published end point and at the best point;</span>
<span class="sd">- ``covariances.npz``: Sigma at the published end point and at the best point;</span>
<span class="sd">- ``graph_animals_&lt;method&gt;_*.dat``: nodes and edges of the two animals graphs,</span>
<span class="sd">  ready to draw (see ``graph_tables.py``);</span>
<span class="sd">- ``convergence.tex`` + ``convergence.json``: a PGFPlots preview and its</span>
<span class="sd">  provenance sidecar, for the ``register`` action.</span>

<span class="sd">The cost of hdrlib and the published cost are compared at the published end</span>
<span class="sd">point; a relative difference above 1e-9 aborts the run, since the</span>
<span class="sd">continuation would then not be on the same problem.</span>

<span class="sd">    uv run python 3-learning/graph_factor/convergence/main.py --storage_path &lt;dir&gt;</span>
<span class="sd">&quot;&quot;&quot;</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">__future__</span><span class="w"> </span><span class="kn">import</span> <span class="n">annotations</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">json</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">math</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">subprocess</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">sys</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">pathlib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Path</span>

<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.devices</span><span class="w"> </span><span class="kn">import</span> <span class="n">Device</span><span class="p">,</span> <span class="n">to_device</span><span class="p">,</span> <span class="n">to_numpy</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.mc</span><span class="w"> </span><span class="kn">import</span> <span class="n">make_mc_parser</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.manifolds</span><span class="w"> </span><span class="kn">import</span> <span class="n">HermitianPositiveDefinite</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.core.optim</span><span class="w"> </span><span class="kn">import</span> <span class="n">riemannian_conjugate_gradient</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">graph_tables</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">hdrlib.learning.graphs</span><span class="w"> </span><span class="kn">import</span> <span class="p">(</span>
    <span class="n">FactorModelManifold</span><span class="p">,</span> <span class="n">factor_to_covariance</span><span class="p">,</span> <span class="n">graph_cost</span><span class="p">,</span> <span class="n">graph_egrad</span><span class="p">)</span>

<span class="n">HERE</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="vm">__file__</span><span class="p">)</span><span class="o">.</span><span class="n">resolve</span><span class="p">()</span><span class="o">.</span><span class="n">parent</span>
<span class="n">ROOT</span> <span class="o">=</span> <span class="n">HERE</span><span class="o">.</span><span class="n">parents</span><span class="p">[</span><span class="mi">2</span><span class="p">]</span>
<span class="n">REPO_URL</span> <span class="o">=</span> <span class="s2">&quot;https://github.com/ahippert/graphfactormodel&quot;</span>
<span class="n">REF_COMMIT</span> <span class="o">=</span> <span class="s2">&quot;c9489d3&quot;</span>
<span class="n">REF_ENV</span> <span class="o">=</span> <span class="p">[</span><span class="s2">&quot;--python&quot;</span><span class="p">,</span> <span class="s2">&quot;3.10&quot;</span><span class="p">,</span> <span class="s2">&quot;--with&quot;</span><span class="p">,</span> <span class="s2">&quot;numpy&lt;1.24&quot;</span><span class="p">,</span> <span class="s2">&quot;--with&quot;</span><span class="p">,</span> <span class="s2">&quot;scipy&lt;1.11&quot;</span><span class="p">]</span>
<span class="n">HOMOTOPY</span> <span class="o">=</span> <span class="p">[</span><span class="mf">1e-3</span><span class="p">,</span> <span class="mf">1e-5</span><span class="p">,</span> <span class="mf">1e-7</span><span class="p">,</span> <span class="mf">1e-9</span><span class="p">,</span> <span class="mf">1e-12</span><span class="p">]</span>


<span class="k">def</span><span class="w"> </span><span class="nf">parse_args</span><span class="p">():</span>
    <span class="n">p</span> <span class="o">=</span> <span class="n">make_mc_parser</span><span class="p">(</span><span class="vm">__doc__</span><span class="p">)</span>
    <span class="n">p</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--storage_path&quot;</span><span class="p">,</span> <span class="s2">&quot;--storage-path&quot;</span><span class="p">,</span> <span class="n">dest</span><span class="o">=</span><span class="s2">&quot;storage_path&quot;</span><span class="p">,</span> <span class="n">required</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">p</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--backend&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="s2">&quot;numpy&quot;</span><span class="p">,</span>
                   <span class="n">help</span><span class="o">=</span><span class="s2">&quot;hdrlib device for steps 2 and 3, e.g. numpy, torch-cpu, torch-cuda (float64 only).&quot;</span><span class="p">)</span>
    <span class="n">p</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--ref-cache&quot;</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="nb">str</span><span class="p">(</span><span class="n">ROOT</span> <span class="o">/</span> <span class="s2">&quot;data&quot;</span> <span class="o">/</span> <span class="s2">&quot;graphs&quot;</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;graphfactormodel-</span><span class="si">{</span><span class="n">REF_COMMIT</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">),</span>
                   <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Where the published repository is checked out (cloned if absent).&quot;</span><span class="p">)</span>
    <span class="n">p</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--max-iterations&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">int</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mi">20000</span><span class="p">,</span>
                   <span class="n">help</span><span class="o">=</span><span class="s2">&quot;Budget of the continuation and of each homotopy stage.&quot;</span><span class="p">)</span>
    <span class="n">p</span><span class="o">.</span><span class="n">add_argument</span><span class="p">(</span><span class="s2">&quot;--edge-tol&quot;</span><span class="p">,</span> <span class="nb">type</span><span class="o">=</span><span class="nb">float</span><span class="p">,</span> <span class="n">default</span><span class="o">=</span><span class="mf">1e-2</span><span class="p">,</span>
                   <span class="n">help</span><span class="o">=</span><span class="s2">&quot;An edge is |partial correlation| above this value.&quot;</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">p</span><span class="o">.</span><span class="n">parse_args</span><span class="p">()</span>


<span class="k">def</span><span class="w"> </span><span class="nf">fetch_reference</span><span class="p">(</span><span class="n">path</span><span class="p">:</span> <span class="n">Path</span><span class="p">)</span> <span class="o">-&gt;</span> <span class="n">Path</span><span class="p">:</span>
    <span class="k">if</span> <span class="ow">not</span> <span class="p">(</span><span class="n">path</span> <span class="o">/</span> <span class="s2">&quot;.git&quot;</span><span class="p">)</span><span class="o">.</span><span class="n">exists</span><span class="p">():</span>
        <span class="n">subprocess</span><span class="o">.</span><span class="n">run</span><span class="p">([</span><span class="s2">&quot;git&quot;</span><span class="p">,</span> <span class="s2">&quot;clone&quot;</span><span class="p">,</span> <span class="s2">&quot;-q&quot;</span><span class="p">,</span> <span class="n">REPO_URL</span><span class="p">,</span> <span class="nb">str</span><span class="p">(</span><span class="n">path</span><span class="p">)],</span> <span class="n">check</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">subprocess</span><span class="o">.</span><span class="n">run</span><span class="p">([</span><span class="s2">&quot;git&quot;</span><span class="p">,</span> <span class="s2">&quot;-C&quot;</span><span class="p">,</span> <span class="nb">str</span><span class="p">(</span><span class="n">path</span><span class="p">),</span> <span class="s2">&quot;checkout&quot;</span><span class="p">,</span> <span class="s2">&quot;-q&quot;</span><span class="p">,</span> <span class="n">REF_COMMIT</span><span class="p">],</span> <span class="n">check</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">head</span> <span class="o">=</span> <span class="n">subprocess</span><span class="o">.</span><span class="n">run</span><span class="p">([</span><span class="s2">&quot;git&quot;</span><span class="p">,</span> <span class="s2">&quot;-C&quot;</span><span class="p">,</span> <span class="nb">str</span><span class="p">(</span><span class="n">path</span><span class="p">),</span> <span class="s2">&quot;rev-parse&quot;</span><span class="p">,</span> <span class="s2">&quot;HEAD&quot;</span><span class="p">],</span>
                          <span class="n">check</span><span class="o">=</span><span class="kc">True</span><span class="p">,</span> <span class="n">capture_output</span><span class="o">=</span><span class="kc">True</span><span class="p">,</span> <span class="n">text</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span><span class="o">.</span><span class="n">stdout</span><span class="o">.</span><span class="n">strip</span><span class="p">()</span>
    <span class="k">if</span> <span class="ow">not</span> <span class="n">head</span><span class="o">.</span><span class="n">startswith</span><span class="p">(</span><span class="n">REF_COMMIT</span><span class="p">):</span>
        <span class="n">sys</span><span class="o">.</span><span class="n">exit</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;reference checkout is at </span><span class="si">{</span><span class="n">head</span><span class="si">}</span><span class="s2">, expected </span><span class="si">{</span><span class="n">REF_COMMIT</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">path</span>


<span class="k">def</span><span class="w"> </span><span class="nf">run_reference</span><span class="p">(</span><span class="n">repo</span><span class="p">:</span> <span class="n">Path</span><span class="p">,</span> <span class="n">out</span><span class="p">:</span> <span class="n">Path</span><span class="p">)</span> <span class="o">-&gt;</span> <span class="kc">None</span><span class="p">:</span>
    <span class="n">cmd</span> <span class="o">=</span> <span class="p">[</span><span class="s2">&quot;uv&quot;</span><span class="p">,</span> <span class="s2">&quot;run&quot;</span><span class="p">,</span> <span class="s2">&quot;-q&quot;</span><span class="p">,</span> <span class="s2">&quot;--isolated&quot;</span><span class="p">,</span> <span class="s2">&quot;--no-project&quot;</span><span class="p">,</span> <span class="o">*</span><span class="n">REF_ENV</span><span class="p">,</span>
           <span class="s2">&quot;python&quot;</span><span class="p">,</span> <span class="s2">&quot;-u&quot;</span><span class="p">,</span> <span class="nb">str</span><span class="p">(</span><span class="n">HERE</span> <span class="o">/</span> <span class="s2">&quot;reference_run.py&quot;</span><span class="p">),</span> <span class="nb">str</span><span class="p">(</span><span class="n">repo</span><span class="p">),</span> <span class="nb">str</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;reference.npz&quot;</span><span class="p">)]</span>
    <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;reference_stdout.txt&quot;</span><span class="p">,</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">log</span><span class="p">:</span>
        <span class="n">subprocess</span><span class="o">.</span><span class="n">run</span><span class="p">(</span><span class="n">cmd</span><span class="p">,</span> <span class="n">check</span><span class="o">=</span><span class="kc">True</span><span class="p">,</span> <span class="n">stdout</span><span class="o">=</span><span class="n">log</span><span class="p">,</span> <span class="n">stderr</span><span class="o">=</span><span class="n">subprocess</span><span class="o">.</span><span class="n">STDOUT</span><span class="p">)</span>


<span class="c1"># Modularity printed under each graph of the article (Fig. 1 animals, Fig. 2 GNSS)</span>
<span class="n">PAPER_MODULARITY</span> <span class="o">=</span> <span class="p">{</span>
    <span class="s2">&quot;animals_GGM&quot;</span><span class="p">:</span> <span class="mf">0.54</span><span class="p">,</span> <span class="s2">&quot;animals_EGM&quot;</span><span class="p">:</span> <span class="mf">0.44</span><span class="p">,</span> <span class="s2">&quot;animals_GGFM&quot;</span><span class="p">:</span> <span class="mf">0.79</span><span class="p">,</span> <span class="s2">&quot;animals_EGFM&quot;</span><span class="p">:</span> <span class="mf">0.80</span><span class="p">,</span>
    <span class="s2">&quot;animals_GGMzero&quot;</span><span class="p">:</span> <span class="mf">0.54</span><span class="p">,</span>  <span class="c1"># GGM again, earlier version of the script</span>
    <span class="s2">&quot;gnss_GGM&quot;</span><span class="p">:</span> <span class="mf">0.51</span><span class="p">,</span> <span class="s2">&quot;gnss_EGM&quot;</span><span class="p">:</span> <span class="mf">0.59</span><span class="p">,</span> <span class="s2">&quot;gnss_GGFM&quot;</span><span class="p">:</span> <span class="mf">0.61</span><span class="p">,</span> <span class="s2">&quot;gnss_EGFM&quot;</span><span class="p">:</span> <span class="mf">0.60</span><span class="p">,</span>
<span class="p">}</span>
<span class="n">GNSS_STATIONS</span> <span class="o">=</span> <span class="p">(</span><span class="s2">&quot;BOMG BORG CASG CRAG DERG DSRG ENCG ENOG FERG FJAG FOAG FREG GBNG GBSG &quot;</span>
                 <span class="s2">&quot;GITG GPNG GPSG HDLG PRAG RVLG SNEG TRCG&quot;</span><span class="p">)</span><span class="o">.</span><span class="n">split</span><span class="p">()</span>


<span class="k">def</span><span class="w"> </span><span class="nf">paper_adjacency</span><span class="p">(</span><span class="n">sigma</span><span class="p">,</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">name</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Weighted adjacency of the article&#39;s graph, see paper_graph.&quot;&quot;&quot;</span>
    <span class="n">A</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">inv</span><span class="p">(</span><span class="n">sigma</span><span class="p">)</span> <span class="k">if</span> <span class="n">geometry</span> <span class="o">==</span> <span class="s2">&quot;SPD&quot;</span> <span class="k">else</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">pinv</span><span class="p">(</span><span class="n">sigma</span><span class="p">)</span>
    <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;animals&quot;</span><span class="p">:</span>
        <span class="n">A</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">abs</span><span class="p">(</span><span class="n">A</span><span class="p">)</span>  <span class="c1"># benchmark_gps.py keeps the sign of the coefficients</span>
    <span class="n">tol</span> <span class="o">=</span> <span class="mf">1e-2</span> <span class="k">if</span> <span class="n">geometry</span> <span class="o">!=</span> <span class="s2">&quot;SPD&quot;</span> <span class="k">else</span> <span class="p">{</span><span class="s2">&quot;animals&quot;</span><span class="p">:</span> <span class="mf">1e-1</span><span class="p">,</span> <span class="s2">&quot;gnss&quot;</span><span class="p">:</span> <span class="mf">2.5e-2</span><span class="p">}[</span><span class="n">name</span><span class="p">]</span>
    <span class="n">A</span><span class="p">[</span><span class="n">np</span><span class="o">.</span><span class="n">abs</span><span class="p">(</span><span class="n">A</span><span class="p">)</span> <span class="o">&lt;</span> <span class="n">tol</span><span class="p">]</span> <span class="o">=</span> <span class="mf">0.0</span>
    <span class="n">np</span><span class="o">.</span><span class="n">fill_diagonal</span><span class="p">(</span><span class="n">A</span><span class="p">,</span> <span class="mf">0.0</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">A</span>


<span class="k">def</span><span class="w"> </span><span class="nf">paper_graph</span><span class="p">(</span><span class="n">sigma</span><span class="p">,</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">name</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;The graph as benchmark_animal.py / benchmark_gps.py build it at c9489d3:</span>
<span class="sd">    P = inv(Sigma) (pinv for the factor model), entries of |P| below 1e-2 (factor),</span>
<span class="sd">    1e-1 (SPD, animals) or 2.5e-2 (SPD, GNSS) set to zero, no diagonal, weighted by</span>
<span class="sd">    |P_ij| for animals and by P_ij, with its sign, for GNSS; modularity of the</span>
<span class="sd">    greedy communities (networkx), communities by label propagation.&quot;&quot;&quot;</span>
    <span class="kn">import</span><span class="w"> </span><span class="nn">networkx</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">nx</span>
    <span class="kn">from</span><span class="w"> </span><span class="nn">networkx.algorithms</span><span class="w"> </span><span class="kn">import</span> <span class="n">community</span> <span class="k">as</span> <span class="n">nx_comm</span>

    <span class="n">A</span> <span class="o">=</span> <span class="n">paper_adjacency</span><span class="p">(</span><span class="n">sigma</span><span class="p">,</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">name</span><span class="p">)</span>
    <span class="n">G</span> <span class="o">=</span> <span class="n">nx</span><span class="o">.</span><span class="n">from_numpy_array</span><span class="p">(</span><span class="n">A</span><span class="p">)</span>
    <span class="n">m</span> <span class="o">=</span> <span class="n">nx_comm</span><span class="o">.</span><span class="n">modularity</span><span class="p">(</span><span class="n">G</span><span class="p">,</span> <span class="n">nx_comm</span><span class="o">.</span><span class="n">greedy_modularity_communities</span><span class="p">(</span><span class="n">G</span><span class="p">))</span> <span class="k">if</span> <span class="n">G</span><span class="o">.</span><span class="n">number_of_edges</span><span class="p">()</span> <span class="k">else</span> <span class="nb">float</span><span class="p">(</span><span class="s2">&quot;nan&quot;</span><span class="p">)</span>
    <span class="k">return</span> <span class="n">G</span><span class="o">.</span><span class="n">number_of_edges</span><span class="p">(),</span> <span class="n">m</span><span class="p">,</span> <span class="p">[</span><span class="nb">sorted</span><span class="p">(</span><span class="n">c</span><span class="p">)</span> <span class="k">for</span> <span class="n">c</span> <span class="ow">in</span> <span class="n">nx_comm</span><span class="o">.</span><span class="n">label_propagation_communities</span><span class="p">(</span><span class="n">G</span><span class="p">)]</span>


<span class="k">def</span><span class="w"> </span><span class="nf">n_edges</span><span class="p">(</span><span class="n">sigma</span><span class="p">,</span> <span class="n">tol</span><span class="p">):</span>
    <span class="n">P</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">linalg</span><span class="o">.</span><span class="n">inv</span><span class="p">(</span><span class="n">sigma</span><span class="p">)</span>
    <span class="n">d</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">sqrt</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">diag</span><span class="p">(</span><span class="n">P</span><span class="p">))</span>
    <span class="n">rho</span> <span class="o">=</span> <span class="o">-</span><span class="n">P</span> <span class="o">/</span> <span class="n">np</span><span class="o">.</span><span class="n">outer</span><span class="p">(</span><span class="n">d</span><span class="p">,</span> <span class="n">d</span><span class="p">)</span>
    <span class="n">off</span> <span class="o">=</span> <span class="o">~</span><span class="n">np</span><span class="o">.</span><span class="n">eye</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">d</span><span class="p">),</span> <span class="n">dtype</span><span class="o">=</span><span class="nb">bool</span><span class="p">)</span>
    <span class="k">return</span> <span class="nb">int</span><span class="p">((</span><span class="n">np</span><span class="o">.</span><span class="n">abs</span><span class="p">(</span><span class="n">rho</span><span class="p">[</span><span class="n">off</span><span class="p">])</span> <span class="o">&gt;</span> <span class="n">tol</span><span class="p">)</span><span class="o">.</span><span class="n">sum</span><span class="p">()</span> <span class="o">//</span> <span class="mi">2</span><span class="p">)</span>


<span class="k">def</span><span class="w"> </span><span class="nf">problem</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">p</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span><span class="p">):</span>
    <span class="k">if</span> <span class="n">geometry</span> <span class="o">==</span> <span class="s2">&quot;SPD&quot;</span><span class="p">:</span>
        <span class="n">manifold</span> <span class="o">=</span> <span class="n">HermitianPositiveDefinite</span><span class="p">(</span><span class="n">p</span><span class="p">)</span>
        <span class="k">return</span> <span class="n">manifold</span><span class="p">,</span> <span class="p">(</span><span class="k">lambda</span> <span class="n">s</span><span class="p">:</span> <span class="n">graph_cost</span><span class="p">(</span><span class="n">s</span><span class="p">,</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span><span class="p">)),</span> <span class="p">(</span><span class="k">lambda</span> <span class="n">s</span><span class="p">:</span> <span class="n">graph_egrad</span><span class="p">(</span><span class="n">s</span><span class="p">,</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span><span class="p">))</span>
    <span class="n">manifold</span> <span class="o">=</span> <span class="n">FactorModelManifold</span><span class="p">(</span><span class="n">p</span><span class="p">,</span> <span class="n">k</span><span class="p">)</span>

    <span class="k">def</span><span class="w"> </span><span class="nf">cost</span><span class="p">(</span><span class="n">t</span><span class="p">):</span>
        <span class="k">return</span> <span class="n">graph_cost</span><span class="p">(</span><span class="n">factor_to_covariance</span><span class="p">(</span><span class="n">t</span><span class="p">),</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span><span class="p">)</span>

    <span class="k">def</span><span class="w"> </span><span class="nf">egrad</span><span class="p">(</span><span class="n">t</span><span class="p">):</span>
        <span class="k">return</span> <span class="n">manifold</span><span class="o">.</span><span class="n">differential_adjoint</span><span class="p">(</span><span class="n">t</span><span class="p">,</span> <span class="n">graph_egrad</span><span class="p">(</span><span class="n">factor_to_covariance</span><span class="p">(</span><span class="n">t</span><span class="p">),</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span><span class="p">))</span>
    <span class="k">return</span> <span class="n">manifold</span><span class="p">,</span> <span class="n">cost</span><span class="p">,</span> <span class="n">egrad</span>


<span class="k">def</span><span class="w"> </span><span class="nf">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x</span><span class="p">):</span>
    <span class="k">return</span> <span class="n">to_numpy</span><span class="p">(</span><span class="n">x</span> <span class="k">if</span> <span class="n">geometry</span> <span class="o">==</span> <span class="s2">&quot;SPD&quot;</span> <span class="k">else</span> <span class="n">factor_to_covariance</span><span class="p">(</span><span class="n">x</span><span class="p">))</span>


<span class="k">def</span><span class="w"> </span><span class="nf">main</span><span class="p">():</span>
    <span class="n">args</span> <span class="o">=</span> <span class="n">parse_args</span><span class="p">()</span>
    <span class="n">out</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">storage_path</span><span class="p">)</span>
    <span class="n">out</span><span class="o">.</span><span class="n">mkdir</span><span class="p">(</span><span class="n">parents</span><span class="o">=</span><span class="kc">True</span><span class="p">,</span> <span class="n">exist_ok</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>
    <span class="n">device</span> <span class="o">=</span> <span class="n">Device</span><span class="o">.</span><span class="n">from_str</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">backend</span><span class="p">)</span>
    <span class="n">dev</span> <span class="o">=</span> <span class="k">lambda</span> <span class="n">a</span><span class="p">:</span> <span class="n">to_device</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">asarray</span><span class="p">(</span><span class="n">a</span><span class="p">,</span> <span class="n">dtype</span><span class="o">=</span><span class="n">np</span><span class="o">.</span><span class="n">float64</span><span class="p">),</span> <span class="n">device</span><span class="p">)</span>  <span class="c1"># noqa: E731</span>

    <span class="n">repo</span> <span class="o">=</span> <span class="n">fetch_reference</span><span class="p">(</span><span class="n">Path</span><span class="p">(</span><span class="n">args</span><span class="o">.</span><span class="n">ref_cache</span><span class="p">))</span>
    <span class="k">if</span> <span class="ow">not</span> <span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;reference.npz&quot;</span><span class="p">)</span><span class="o">.</span><span class="n">exists</span><span class="p">():</span>
        <span class="n">run_reference</span><span class="p">(</span><span class="n">repo</span><span class="p">,</span> <span class="n">out</span><span class="p">)</span>
    <span class="n">ref</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">load</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;reference.npz&quot;</span><span class="p">)</span>
    <span class="n">meta</span> <span class="o">=</span> <span class="n">json</span><span class="o">.</span><span class="n">loads</span><span class="p">(</span><span class="nb">str</span><span class="p">(</span><span class="n">ref</span><span class="p">[</span><span class="s2">&quot;meta&quot;</span><span class="p">]))</span>

    <span class="n">traj</span><span class="p">,</span> <span class="n">rows</span><span class="p">,</span> <span class="n">communities</span><span class="p">,</span> <span class="n">covariances</span> <span class="o">=</span> <span class="p">{},</span> <span class="p">[],</span> <span class="p">{},</span> <span class="p">{}</span>
    <span class="kn">import</span><span class="w"> </span><span class="nn">scipy.io</span>
    <span class="n">names</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;animals&quot;</span><span class="p">:</span> <span class="p">[</span><span class="nb">str</span><span class="p">(</span><span class="n">n</span><span class="p">)</span> <span class="k">for</span> <span class="n">n</span> <span class="ow">in</span> <span class="n">np</span><span class="o">.</span><span class="n">hstack</span><span class="p">(</span><span class="n">np</span><span class="o">.</span><span class="n">hstack</span><span class="p">(</span>  <span class="c1"># as in benchmark_animal.py</span>
                 <span class="n">scipy</span><span class="o">.</span><span class="n">io</span><span class="o">.</span><span class="n">loadmat</span><span class="p">(</span><span class="n">repo</span> <span class="o">/</span> <span class="s2">&quot;data&quot;</span> <span class="o">/</span> <span class="s2">&quot;animals.mat&quot;</span><span class="p">)[</span><span class="s2">&quot;names&quot;</span><span class="p">]))],</span>
             <span class="s2">&quot;gnss&quot;</span><span class="p">:</span> <span class="n">GNSS_STATIONS</span><span class="p">}</span>
    <span class="k">for</span> <span class="n">tag</span><span class="p">,</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">meta</span><span class="o">.</span><span class="n">items</span><span class="p">():</span>
        <span class="n">name</span><span class="p">,</span> <span class="n">method</span> <span class="o">=</span> <span class="n">tag</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;_&quot;</span><span class="p">)</span>
        <span class="n">X</span> <span class="o">=</span> <span class="n">dev</span><span class="p">(</span><span class="n">ref</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">_X&quot;</span><span class="p">])</span>
        <span class="n">p</span> <span class="o">=</span> <span class="n">X</span><span class="o">.</span><span class="n">shape</span><span class="p">[</span><span class="mi">1</span><span class="p">]</span>
        <span class="n">geometry</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span> <span class="o">=</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;geometry&quot;</span><span class="p">],</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;rank&quot;</span><span class="p">],</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;df&quot;</span><span class="p">],</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;lambdas&quot;</span><span class="p">][</span><span class="o">-</span><span class="mi">1</span><span class="p">],</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;eps&quot;</span><span class="p">]</span>
        <span class="n">last</span> <span class="o">=</span> <span class="nb">len</span><span class="p">(</span><span class="n">m</span><span class="p">[</span><span class="s2">&quot;lambdas&quot;</span><span class="p">])</span> <span class="o">-</span> <span class="mi">1</span>
        <span class="n">pub_cost</span> <span class="o">=</span> <span class="n">ref</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_seg</span><span class="si">{</span><span class="n">last</span><span class="si">}</span><span class="s2">_cost&quot;</span><span class="p">]</span>
        <span class="n">pub_grad</span> <span class="o">=</span> <span class="n">ref</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_seg</span><span class="si">{</span><span class="n">last</span><span class="si">}</span><span class="s2">_gradnorm&quot;</span><span class="p">]</span>
        <span class="n">x_pub</span> <span class="o">=</span> <span class="p">(</span><span class="n">dev</span><span class="p">(</span><span class="n">ref</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_sigma&quot;</span><span class="p">])</span> <span class="k">if</span> <span class="n">geometry</span> <span class="o">==</span> <span class="s2">&quot;SPD&quot;</span>
                 <span class="k">else</span> <span class="p">[</span><span class="n">dev</span><span class="p">(</span><span class="n">ref</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_theta</span><span class="si">{</span><span class="n">i</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">])</span> <span class="k">for</span> <span class="n">i</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="mi">3</span><span class="p">)])</span>

        <span class="c1"># same problem? (hdrlib cost vs published cost at the published end point)</span>
        <span class="n">manifold</span><span class="p">,</span> <span class="n">cost</span><span class="p">,</span> <span class="n">egrad</span> <span class="o">=</span> <span class="n">problem</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">p</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">eps</span><span class="p">)</span>
        <span class="n">f0</span> <span class="o">=</span> <span class="nb">float</span><span class="p">(</span><span class="n">to_numpy</span><span class="p">(</span><span class="n">cost</span><span class="p">(</span><span class="n">x_pub</span><span class="p">)))</span>
        <span class="n">rel</span> <span class="o">=</span> <span class="nb">abs</span><span class="p">(</span><span class="n">f0</span> <span class="o">-</span> <span class="n">pub_cost</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">])</span> <span class="o">/</span> <span class="nb">abs</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">])</span>
        <span class="k">if</span> <span class="n">rel</span> <span class="o">&gt;</span> <span class="mf">1e-9</span><span class="p">:</span>
            <span class="n">sys</span><span class="o">.</span><span class="n">exit</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">: hdrlib cost </span><span class="si">{</span><span class="n">f0</span><span class="si">!r}</span><span class="s2"> != published </span><span class="si">{</span><span class="n">pub_cost</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span><span class="si">!r}</span><span class="s2"> (rel </span><span class="si">{</span><span class="n">rel</span><span class="si">:</span><span class="s2">.1e</span><span class="si">}</span><span class="s2">)&quot;</span><span class="p">)</span>

        <span class="c1"># step 2: continue on the same cost</span>
        <span class="n">x_cont</span><span class="p">,</span> <span class="n">h_cont</span> <span class="o">=</span> <span class="n">riemannian_conjugate_gradient</span><span class="p">(</span><span class="n">manifold</span><span class="p">,</span> <span class="n">cost</span><span class="p">,</span> <span class="n">egrad</span><span class="p">,</span> <span class="n">x_pub</span><span class="p">,</span>
                                                       <span class="n">max_iterations</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">max_iterations</span><span class="p">)</span>
        <span class="c1"># step 3: eps-homotopy from the published end point, scored on the exact cost</span>
        <span class="n">x_hom</span><span class="p">,</span> <span class="n">reasons</span><span class="p">,</span> <span class="n">stages</span><span class="p">,</span> <span class="n">done</span> <span class="o">=</span> <span class="n">x_pub</span><span class="p">,</span> <span class="p">[],</span> <span class="p">[],</span> <span class="nb">len</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">)</span> <span class="o">-</span> <span class="mi">1</span>
        <span class="k">for</span> <span class="n">e</span> <span class="ow">in</span> <span class="n">HOMOTOPY</span><span class="p">:</span>
            <span class="n">man_e</span><span class="p">,</span> <span class="n">cost_e</span><span class="p">,</span> <span class="n">egrad_e</span> <span class="o">=</span> <span class="n">problem</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">p</span><span class="p">,</span> <span class="n">k</span><span class="p">,</span> <span class="n">X</span><span class="p">,</span> <span class="n">df</span><span class="p">,</span> <span class="n">lam</span><span class="p">,</span> <span class="n">e</span><span class="p">)</span>
            <span class="n">x_hom</span><span class="p">,</span> <span class="n">h</span> <span class="o">=</span> <span class="n">riemannian_conjugate_gradient</span><span class="p">(</span><span class="n">man_e</span><span class="p">,</span> <span class="n">cost_e</span><span class="p">,</span> <span class="n">egrad_e</span><span class="p">,</span> <span class="n">x_hom</span><span class="p">,</span>
                                                     <span class="n">max_iterations</span><span class="o">=</span><span class="n">args</span><span class="o">.</span><span class="n">max_iterations</span><span class="p">)</span>
            <span class="n">done</span> <span class="o">+=</span> <span class="n">h</span><span class="p">[</span><span class="s2">&quot;iterations&quot;</span><span class="p">]</span>
            <span class="c1"># exact cost (eps of the article) at the end of the stage</span>
            <span class="n">stages</span><span class="o">.</span><span class="n">append</span><span class="p">((</span><span class="n">done</span><span class="p">,</span> <span class="nb">float</span><span class="p">(</span><span class="n">to_numpy</span><span class="p">(</span><span class="n">cost</span><span class="p">(</span><span class="n">x_hom</span><span class="p">))),</span> <span class="n">h</span><span class="p">[</span><span class="s2">&quot;final_grad_norm&quot;</span><span class="p">],</span> <span class="n">e</span><span class="p">))</span>
            <span class="n">reasons</span><span class="o">.</span><span class="n">append</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">e</span><span class="si">:</span><span class="s2">g</span><span class="si">}</span><span class="s2">:</span><span class="si">{</span><span class="n">h</span><span class="p">[</span><span class="s1">&#39;reason&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2">:</span><span class="si">{</span><span class="n">h</span><span class="p">[</span><span class="s1">&#39;iterations&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2">:</span><span class="si">{</span><span class="n">h</span><span class="p">[</span><span class="s1">&#39;final_grad_norm&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">.1e</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
        <span class="n">f_hom</span> <span class="o">=</span> <span class="nb">float</span><span class="p">(</span><span class="n">to_numpy</span><span class="p">(</span><span class="n">cost</span><span class="p">(</span><span class="n">x_hom</span><span class="p">)))</span>
        <span class="n">f_cont</span> <span class="o">=</span> <span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;cost&quot;</span><span class="p">][</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span>
        <span class="n">f_best</span> <span class="o">=</span> <span class="nb">min</span><span class="p">(</span><span class="n">f_cont</span><span class="p">,</span> <span class="n">f_hom</span><span class="p">,</span> <span class="nb">float</span><span class="p">(</span><span class="n">pub_cost</span><span class="o">.</span><span class="n">min</span><span class="p">()))</span>

        <span class="n">c</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">([</span><span class="n">pub_cost</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">asarray</span><span class="p">(</span><span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;cost&quot;</span><span class="p">][</span><span class="mi">1</span><span class="p">:])])</span>
        <span class="n">g</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">concatenate</span><span class="p">([</span><span class="n">pub_grad</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">asarray</span><span class="p">(</span><span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;grad_norm&quot;</span><span class="p">][</span><span class="mi">1</span><span class="p">:])])</span>
        <span class="n">phase</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">r_</span><span class="p">[</span><span class="n">np</span><span class="o">.</span><span class="n">zeros</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">),</span> <span class="nb">int</span><span class="p">),</span> <span class="n">np</span><span class="o">.</span><span class="n">ones</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;cost&quot;</span><span class="p">])</span> <span class="o">-</span> <span class="mi">1</span><span class="p">,</span> <span class="nb">int</span><span class="p">)]</span>
        <span class="n">traj</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_cost&quot;</span><span class="p">],</span> <span class="n">traj</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_grad&quot;</span><span class="p">],</span> <span class="n">traj</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_phase&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">c</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">phase</span>
        <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">.dat&quot;</span><span class="p">,</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
            <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="s2">&quot;it</span><span class="se">\t</span><span class="s2">gap</span><span class="se">\t</span><span class="s2">grad</span><span class="se">\t</span><span class="s2">phase</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
            <span class="k">for</span> <span class="n">i</span><span class="p">,</span> <span class="p">(</span><span class="n">ci</span><span class="p">,</span> <span class="n">gi</span><span class="p">,</span> <span class="n">ph</span><span class="p">)</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="nb">zip</span><span class="p">(</span><span class="n">c</span><span class="p">,</span> <span class="n">g</span><span class="p">,</span> <span class="n">phase</span><span class="p">)):</span>
                <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">i</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="nb">max</span><span class="p">(</span><span class="n">ci</span><span class="w"> </span><span class="o">-</span><span class="w"> </span><span class="n">f_best</span><span class="p">,</span><span class="w"> </span><span class="mf">1e-16</span><span class="p">)</span><span class="si">:</span><span class="s2">.6e</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">gi</span><span class="si">:</span><span class="s2">.6e</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">ph</span><span class="si">}</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
        <span class="c1"># homotopy: one row per stage end, exact cost; grad = final gradient norm of the</span>
        <span class="c1"># smoothed problem of that stage (eps in the last column)</span>
        <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_homotopy.dat&quot;</span><span class="p">,</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
            <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="s2">&quot;it</span><span class="se">\t</span><span class="s2">gap</span><span class="se">\t</span><span class="s2">grad</span><span class="se">\t</span><span class="s2">eps</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
            <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="nb">len</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">)</span><span class="w"> </span><span class="o">-</span><span class="w"> </span><span class="mi">1</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="nb">max</span><span class="p">(</span><span class="nb">float</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">])</span><span class="w"> </span><span class="o">-</span><span class="w"> </span><span class="n">f_best</span><span class="p">,</span><span class="w"> </span><span class="mf">1e-16</span><span class="p">)</span><span class="si">:</span><span class="s2">.6e</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="nb">float</span><span class="p">(</span><span class="n">pub_grad</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">])</span><span class="si">:</span><span class="s2">.6e</span><span class="si">}</span><span class="se">\t</span><span class="s2">nan</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
            <span class="k">for</span> <span class="n">it</span><span class="p">,</span> <span class="n">fe</span><span class="p">,</span> <span class="n">ge</span><span class="p">,</span> <span class="n">e</span> <span class="ow">in</span> <span class="n">stages</span><span class="p">:</span>
                <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">it</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="nb">max</span><span class="p">(</span><span class="n">fe</span><span class="w"> </span><span class="o">-</span><span class="w"> </span><span class="n">f_best</span><span class="p">,</span><span class="w"> </span><span class="mf">1e-16</span><span class="p">)</span><span class="si">:</span><span class="s2">.6e</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">ge</span><span class="si">:</span><span class="s2">.6e</span><span class="si">}</span><span class="se">\t</span><span class="si">{</span><span class="n">e</span><span class="si">:</span><span class="s2">g</span><span class="si">}</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
        <span class="n">rows</span><span class="o">.</span><span class="n">append</span><span class="p">({</span>
            <span class="s2">&quot;config&quot;</span><span class="p">:</span> <span class="n">tag</span><span class="p">,</span> <span class="s2">&quot;geometry&quot;</span><span class="p">:</span> <span class="n">geometry</span><span class="p">,</span> <span class="s2">&quot;rank&quot;</span><span class="p">:</span> <span class="n">k</span><span class="p">,</span> <span class="s2">&quot;df&quot;</span><span class="p">:</span> <span class="n">df</span><span class="p">,</span> <span class="s2">&quot;lambda&quot;</span><span class="p">:</span> <span class="n">lam</span><span class="p">,</span>
            <span class="s2">&quot;pub_iterations&quot;</span><span class="p">:</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;iterations&quot;</span><span class="p">][</span><span class="o">-</span><span class="mi">1</span><span class="p">],</span> <span class="s2">&quot;pub_reason&quot;</span><span class="p">:</span> <span class="n">m</span><span class="p">[</span><span class="s2">&quot;reasons&quot;</span><span class="p">][</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span><span class="o">.</span><span class="n">strip</span><span class="p">(),</span>
            <span class="s2">&quot;pub_cost&quot;</span><span class="p">:</span> <span class="nb">float</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]),</span> <span class="s2">&quot;pub_grad&quot;</span><span class="p">:</span> <span class="nb">float</span><span class="p">(</span><span class="n">pub_grad</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]),</span>
            <span class="s2">&quot;cont_iterations&quot;</span><span class="p">:</span> <span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;iterations&quot;</span><span class="p">],</span> <span class="s2">&quot;cont_reason&quot;</span><span class="p">:</span> <span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;reason&quot;</span><span class="p">],</span>
            <span class="s2">&quot;cont_cost&quot;</span><span class="p">:</span> <span class="n">f_cont</span><span class="p">,</span> <span class="s2">&quot;cont_grad&quot;</span><span class="p">:</span> <span class="n">h_cont</span><span class="p">[</span><span class="s2">&quot;final_grad_norm&quot;</span><span class="p">],</span>
            <span class="s2">&quot;homotopy_cost&quot;</span><span class="p">:</span> <span class="n">f_hom</span><span class="p">,</span> <span class="s2">&quot;homotopy&quot;</span><span class="p">:</span> <span class="s2">&quot; &quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">reasons</span><span class="p">),</span> <span class="s2">&quot;best_cost&quot;</span><span class="p">:</span> <span class="n">f_best</span><span class="p">,</span>
            <span class="s2">&quot;gap_pub&quot;</span><span class="p">:</span> <span class="nb">float</span><span class="p">(</span><span class="n">pub_cost</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">])</span> <span class="o">-</span> <span class="n">f_best</span><span class="p">,</span>
            <span class="s2">&quot;edges_pub&quot;</span><span class="p">:</span> <span class="n">n_edges</span><span class="p">(</span><span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_pub</span><span class="p">),</span> <span class="n">args</span><span class="o">.</span><span class="n">edge_tol</span><span class="p">),</span>
            <span class="s2">&quot;edges_cont&quot;</span><span class="p">:</span> <span class="n">n_edges</span><span class="p">(</span><span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_cont</span><span class="p">),</span> <span class="n">args</span><span class="o">.</span><span class="n">edge_tol</span><span class="p">),</span>
            <span class="s2">&quot;edges_best&quot;</span><span class="p">:</span> <span class="n">n_edges</span><span class="p">(</span><span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_hom</span> <span class="k">if</span> <span class="n">f_hom</span> <span class="o">&lt;=</span> <span class="n">f_cont</span> <span class="k">else</span> <span class="n">x_cont</span><span class="p">),</span> <span class="n">args</span><span class="o">.</span><span class="n">edge_tol</span><span class="p">),</span>
            <span class="s2">&quot;cost_check_rel&quot;</span><span class="p">:</span> <span class="n">rel</span><span class="p">,</span>
        <span class="p">})</span>
        <span class="n">r</span> <span class="o">=</span> <span class="n">rows</span><span class="p">[</span><span class="o">-</span><span class="mi">1</span><span class="p">]</span>
        <span class="n">x_best</span> <span class="o">=</span> <span class="n">x_hom</span> <span class="k">if</span> <span class="n">f_hom</span> <span class="o">&lt;=</span> <span class="n">f_cont</span> <span class="k">else</span> <span class="n">x_cont</span>
        <span class="n">e_pub</span><span class="p">,</span> <span class="n">m_pub</span><span class="p">,</span> <span class="n">comm_pub</span> <span class="o">=</span> <span class="n">paper_graph</span><span class="p">(</span><span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_pub</span><span class="p">),</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">name</span><span class="p">)</span>
        <span class="n">e_best</span><span class="p">,</span> <span class="n">m_best</span><span class="p">,</span> <span class="n">comm_best</span> <span class="o">=</span> <span class="n">paper_graph</span><span class="p">(</span><span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_best</span><span class="p">),</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">name</span><span class="p">)</span>
        <span class="n">r</span><span class="o">.</span><span class="n">update</span><span class="p">({</span><span class="s2">&quot;paper_modularity&quot;</span><span class="p">:</span> <span class="n">PAPER_MODULARITY</span><span class="p">[</span><span class="n">tag</span><span class="p">],</span> <span class="s2">&quot;pub_graph_edges&quot;</span><span class="p">:</span> <span class="n">e_pub</span><span class="p">,</span> <span class="s2">&quot;pub_graph_modularity&quot;</span><span class="p">:</span> <span class="n">m_pub</span><span class="p">,</span>
                  <span class="s2">&quot;best_graph_edges&quot;</span><span class="p">:</span> <span class="n">e_best</span><span class="p">,</span> <span class="s2">&quot;best_graph_modularity&quot;</span><span class="p">:</span> <span class="n">m_best</span><span class="p">})</span>
        <span class="n">covariances</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_published&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_pub</span><span class="p">)</span>
        <span class="n">covariances</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_best&quot;</span><span class="p">]</span> <span class="o">=</span> <span class="n">covariance</span><span class="p">(</span><span class="n">geometry</span><span class="p">,</span> <span class="n">x_best</span><span class="p">)</span>
        <span class="k">if</span> <span class="n">name</span> <span class="o">==</span> <span class="s2">&quot;animals&quot;</span><span class="p">:</span>
            <span class="n">graph_tables</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="n">out</span><span class="p">,</span> <span class="n">tag</span><span class="p">,</span> <span class="n">names</span><span class="p">[</span><span class="n">name</span><span class="p">],</span> <span class="o">*</span><span class="p">(</span><span class="n">paper_adjacency</span><span class="p">(</span><span class="n">covariances</span><span class="p">[</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">}</span><span class="s2">_</span><span class="si">{</span><span class="n">e</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">],</span> <span class="n">geometry</span><span class="p">,</span> <span class="n">name</span><span class="p">)</span>
                                                        <span class="k">for</span> <span class="n">e</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;published&quot;</span><span class="p">,</span> <span class="s2">&quot;best&quot;</span><span class="p">)))</span>
        <span class="n">communities</span><span class="p">[</span><span class="n">tag</span><span class="p">]</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;published_end_point&quot;</span><span class="p">:</span> <span class="n">comm_pub</span><span class="p">,</span> <span class="s2">&quot;best_point&quot;</span><span class="p">:</span> <span class="n">comm_best</span><span class="p">}</span>
        <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">tag</span><span class="si">:</span><span class="s2">14s</span><span class="si">}</span><span class="s2"> published: </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;pub_iterations&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">4d</span><span class="si">}</span><span class="s2"> it (</span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;pub_reason&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2">), |grad| </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;pub_grad&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">.1e</span><span class="si">}</span><span class="s2">, &quot;</span>
              <span class="sa">f</span><span class="s2">&quot;gap </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;gap_pub&#39;</span><span class="p">]</span><span class="si">:</span><span class="s2">.3g</span><span class="si">}</span><span class="s2">, edges </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;edges_pub&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2"> -&gt; continued: </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;cont_iterations&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2"> it &quot;</span>
              <span class="sa">f</span><span class="s2">&quot;(</span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;cont_reason&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2">), edges </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;edges_cont&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2">; best edges </span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="s1">&#39;edges_best&#39;</span><span class="p">]</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="n">flush</span><span class="o">=</span><span class="kc">True</span><span class="p">)</span>

    <span class="n">np</span><span class="o">.</span><span class="n">savez</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;trajectories.npz&quot;</span><span class="p">,</span> <span class="o">**</span><span class="n">traj</span><span class="p">)</span>
    <span class="n">np</span><span class="o">.</span><span class="n">savez</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;covariances.npz&quot;</span><span class="p">,</span> <span class="o">**</span><span class="n">covariances</span><span class="p">)</span>
    <span class="c1"># communities with node names, for comparison with the figures of the article</span>
    <span class="n">named</span> <span class="o">=</span> <span class="p">{</span><span class="n">t</span><span class="p">:</span> <span class="p">{</span><span class="n">k</span><span class="p">:</span> <span class="p">[[</span><span class="n">names</span><span class="p">[</span><span class="n">t</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;_&quot;</span><span class="p">)[</span><span class="mi">0</span><span class="p">]][</span><span class="n">i</span><span class="p">]</span> <span class="k">for</span> <span class="n">i</span> <span class="ow">in</span> <span class="n">c</span><span class="p">]</span> <span class="k">for</span> <span class="n">c</span> <span class="ow">in</span> <span class="n">v</span><span class="p">]</span> <span class="k">for</span> <span class="n">k</span><span class="p">,</span> <span class="n">v</span> <span class="ow">in</span> <span class="n">d</span><span class="o">.</span><span class="n">items</span><span class="p">()}</span>
             <span class="k">for</span> <span class="n">t</span><span class="p">,</span> <span class="n">d</span> <span class="ow">in</span> <span class="n">communities</span><span class="o">.</span><span class="n">items</span><span class="p">()}</span>
    <span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;communities.json&quot;</span><span class="p">)</span><span class="o">.</span><span class="n">write_text</span><span class="p">(</span><span class="n">json</span><span class="o">.</span><span class="n">dumps</span><span class="p">(</span><span class="n">named</span><span class="p">,</span> <span class="n">indent</span><span class="o">=</span><span class="mi">1</span><span class="p">,</span> <span class="n">ensure_ascii</span><span class="o">=</span><span class="kc">False</span><span class="p">))</span>
    <span class="n">keys</span> <span class="o">=</span> <span class="nb">list</span><span class="p">(</span><span class="n">rows</span><span class="p">[</span><span class="mi">0</span><span class="p">])</span>
    <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;summary.tsv&quot;</span><span class="p">,</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
        <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="s2">&quot;</span><span class="se">\t</span><span class="s2">&quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">keys</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
        <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">:</span>
            <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="s2">&quot;</span><span class="se">\t</span><span class="s2">&quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">r</span><span class="p">[</span><span class="n">k</span><span class="p">]</span><span class="si">:</span><span class="s2">.10g</span><span class="si">}</span><span class="s2">&quot;</span> <span class="k">if</span> <span class="nb">isinstance</span><span class="p">(</span><span class="n">r</span><span class="p">[</span><span class="n">k</span><span class="p">],</span> <span class="nb">float</span><span class="p">)</span> <span class="k">else</span> <span class="nb">str</span><span class="p">(</span><span class="n">r</span><span class="p">[</span><span class="n">k</span><span class="p">])</span> <span class="k">for</span> <span class="n">k</span> <span class="ow">in</span> <span class="n">keys</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="n">write_preview</span><span class="p">(</span><span class="n">out</span><span class="p">,</span> <span class="p">[</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;config&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">])</span>
    <span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;convergence.json&quot;</span><span class="p">)</span><span class="o">.</span><span class="n">write_text</span><span class="p">(</span><span class="n">json</span><span class="o">.</span><span class="n">dumps</span><span class="p">({</span>
        <span class="s2">&quot;script&quot;</span><span class="p">:</span> <span class="s2">&quot;3-learning/graph_factor/convergence/main.py&quot;</span><span class="p">,</span>
        <span class="s2">&quot;args&quot;</span><span class="p">:</span> <span class="p">{</span><span class="s2">&quot;reference&quot;</span><span class="p">:</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">REPO_URL</span><span class="si">}</span><span class="s2">@</span><span class="si">{</span><span class="n">REF_COMMIT</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">,</span> <span class="s2">&quot;reference_env&quot;</span><span class="p">:</span> <span class="s2">&quot; &quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">REF_ENV</span><span class="p">),</span>
                 <span class="s2">&quot;max_iterations&quot;</span><span class="p">:</span> <span class="n">args</span><span class="o">.</span><span class="n">max_iterations</span><span class="p">,</span> <span class="s2">&quot;homotopy&quot;</span><span class="p">:</span> <span class="n">HOMOTOPY</span><span class="p">,</span>
                 <span class="s2">&quot;edge_tol&quot;</span><span class="p">:</span> <span class="n">args</span><span class="o">.</span><span class="n">edge_tol</span><span class="p">,</span> <span class="s2">&quot;backend&quot;</span><span class="p">:</span> <span class="n">args</span><span class="o">.</span><span class="n">backend</span><span class="p">},</span>
    <span class="p">},</span> <span class="n">indent</span><span class="o">=</span><span class="mi">2</span><span class="p">))</span>


<span class="k">def</span><span class="w"> </span><span class="nf">write_preview</span><span class="p">(</span><span class="n">out</span><span class="p">:</span> <span class="n">Path</span><span class="p">,</span> <span class="n">tags</span><span class="p">):</span>
<span class="w">    </span><span class="sd">&quot;&quot;&quot;Minimal PGFPlots preview (one panel per configuration); the dissertation</span>
<span class="sd">    figure is written by hand and reads the .dat tables.&quot;&quot;&quot;</span>
    <span class="n">panels</span> <span class="o">=</span> <span class="p">[]</span>
    <span class="k">for</span> <span class="n">t</span> <span class="ow">in</span> <span class="n">tags</span><span class="p">:</span>
        <span class="n">panels</span><span class="o">.</span><span class="n">append</span><span class="p">(</span>
            <span class="s2">&quot;</span><span class="se">\\</span><span class="s2">nextgroupplot[title={&quot;</span> <span class="o">+</span> <span class="n">t</span><span class="o">.</span><span class="n">replace</span><span class="p">(</span><span class="s2">&quot;_&quot;</span><span class="p">,</span> <span class="s2">&quot; &quot;</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;}]</span><span class="se">\n</span><span class="s2">&quot;</span>
            <span class="sa">f</span><span class="s2">&quot;</span><span class="se">\\</span><span class="s2">addplot+[mark=none] table[x=it, y=gap, restrict expr to domain=</span><span class="se">{{\\</span><span class="s2">thisrow</span><span class="se">{{</span><span class="s2">phase</span><span class="se">}}}}{{</span><span class="s2">0:0</span><span class="se">}}</span><span class="s2">] </span><span class="se">{{</span><span class="si">{</span><span class="n">t</span><span class="si">}</span><span class="s2">.dat</span><span class="se">}}</span><span class="s2">;</span><span class="se">\n</span><span class="s2">&quot;</span>
            <span class="sa">f</span><span class="s2">&quot;</span><span class="se">\\</span><span class="s2">addplot+[mark=none, dashed] table[x=it, y=gap, restrict expr to domain=</span><span class="se">{{\\</span><span class="s2">thisrow</span><span class="se">{{</span><span class="s2">phase</span><span class="se">}}}}{{</span><span class="s2">1:1</span><span class="se">}}</span><span class="s2">] </span><span class="se">{{</span><span class="si">{</span><span class="n">t</span><span class="si">}</span><span class="s2">.dat</span><span class="se">}}</span><span class="s2">;&quot;</span><span class="p">)</span>
    <span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="s2">&quot;convergence.tex&quot;</span><span class="p">)</span><span class="o">.</span><span class="n">write_text</span><span class="p">(</span>
        <span class="s2">&quot;</span><span class="se">\\</span><span class="s2">begin</span><span class="si">{tikzpicture}</span><span class="se">\n\\</span><span class="s2">begin</span><span class="si">{groupplot}</span><span class="s2">[group style={group size=2 by 5}, &quot;</span>
        <span class="s2">&quot;xmode=log, ymode=log, width=6cm, height=4cm, xlabel=</span><span class="si">{iteration}</span><span class="s2">, ylabel={$f-f^</span><span class="se">\\</span><span class="s2">star$}]</span><span class="se">\n</span><span class="s2">&quot;</span>
        <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n</span><span class="s2">&quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="n">panels</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n\\</span><span class="s2">end</span><span class="si">{groupplot}</span><span class="se">\n\\</span><span class="s2">end</span><span class="si">{tikzpicture}</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>


<span class="k">if</span> <span class="vm">__name__</span> <span class="o">==</span> <span class="s2">&quot;__main__&quot;</span><span class="p">:</span>
    <span class="n">main</span><span class="p">()</span>
</pre></div>

</div>
</details>

## Parameters

<div class="params">
<div class="param">
<div class="param-head">
<span class="param-flag">--storage_path</span><span class="param-alias">--storage-path</span>
</div>

</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--backend</span><span class="param-default">default <b>numpy</b></span>
</div>
<p class="param-help">hdrlib device for steps 2 and 3, e.g. numpy, torch-cpu, torch-cuda (float64 only).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--ref-cache</span>
</div>
<p class="param-help">Where the published repository is checked out (cloned if absent).</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--max-iterations</span><span class="param-type">int</span><span class="param-default">default <b>20000</b></span>
</div>
<p class="param-help">Budget of the continuation and of each homotopy stage.</p>
</div>
<div class="param">
<div class="param-head">
<span class="param-flag">--edge-tol</span><span class="param-type">float</span><span class="param-default">default <b>0.01</b></span>
</div>
<p class="param-help">An edge is |partial correlation| above this value.</p>
</div>
</div>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/learning_graph_convergence.convergence-ecml.json" data-title="learning_graph_convergence — convergence-ecml"></div>
<details class="exp-params" open>
<summary>parameters · convergence-ecml</summary>
<div class="exp-log-text">--reference graphfactormodel@c9489d3
--max-iterations 20000
--homotopy 0.001 1e-05 1e-07 1e-09 1e-12
--edge-tol 0.01
--backend numpy

commit bda2919 · 2026-12-17</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">animals_GGM    published:  999 it (Terminated - max iterations reached after 20.61 seconds.), |grad| 6.6e+00, gap 1.67, edges 125 -&gt; continued: 0 it (min_step), edges 125; best edges 22
animals_EGM    published:    1 it (Terminated - min stepsize reached after 2 iterations, 0.16 seconds.), |grad| 1.7e+01, gap 17.3, edges 140 -&gt; continued: 0 it (min_step), edges 140; best edges 0
animals_GGFM   published:  999 it (Terminated - max iterations reached after 44.40 seconds.), |grad| 2.5e+01, gap 36.6, edges 56 -&gt; continued: 172 it (min_step), edges 6; best edges 0
animals_EGFM   published:  999 it (Terminated - max iterations reached after 50.26 seconds.), |grad| 8.0e+01, gap 65.3, edges 67 -&gt; continued: 164 it (min_step), edges 2; best edges 0
gnss_GGM       published:  947 it (Terminated - min stepsize reached after 948 iterations, 37.87 seconds.), |grad| 1.5e+01, gap 5.6, edges 48 -&gt; continued: 0 it (min_step), edges 48; best edges 0
gnss_EGM       published:  984 it (Terminated - min stepsize reached after 985 iterations, 41.09 seconds.), |grad| 8.7e+00, gap 3.9, edges 65 -&gt; continued: 0 it (min_step), edges 65; best edges 0
gnss_GGFM      published:  370 it (Terminated - min stepsize reached after 371 iterations, 7.56 seconds.), |grad| 3.5e+00, gap 2.03, edges 51 -&gt; continued: 203 it (min_step), edges 33; best edges 0
gnss_EGFM      published:  999 it (Terminated - max iterations reached after 23.86 seconds.), |grad| 1.1e+01, gap 6.44, edges 45 -&gt; continued: 200 it (min_step), edges 0; best edges 0
animals_GGMzero published:  999 it (Terminated - max iterations reached after 59.94 seconds.), |grad| 9.2e+00, gap 4.77, edges 122 -&gt; continued: 0 it (min_step), edges 122; best edges 22
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">.venv/lib/python3.12/site-packages/numpy/linalg/_linalg.py:2366: RuntimeWarning: divide by zero encountered in slogdet
  sign, logdet = _umath_linalg.slogdet(a, signature=signature)
.venv/lib/python3.12/site-packages/numpy/linalg/_linalg.py:2366: RuntimeWarning: overflow encountered in slogdet
  sign, logdet = _umath_linalg.slogdet(a, signature=signature)
.venv/lib/python3.12/site-packages/numpy/linalg/_linalg.py:2366: RuntimeWarning: invalid value encountered in slogdet
  sign, logdet = _umath_linalg.slogdet(a, signature=signature)
</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/learning_graph_convergence.graphes-animals-converges.json" data-title="learning_graph_convergence — graphes-animals-converges"></div>
<details class="exp-params" open>
<summary>commands · graphes-animals-converges (2)</summary>
<div class="exp-log-text"># commit a58f97a
uv run python 3-learning/graph_factor/convergence/main.py
# commit 9fabcb1
uv run python 3-learning/graph_factor/convergence/converged_graphs.py &lt;out&gt; &lt;tables&gt;</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/learning_graph_convergence.graphes-animals.json" data-title="learning_graph_convergence — graphes-animals"></div>
<details class="exp-params" open>
<summary>commands · graphes-animals (1)</summary>
<div class="exp-log-text">This run writes the graph_animals_*.dat tables itself (graph_tables.py).
# commit a58f97a
uv run python 3-learning/graph_factor/convergence/main.py</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">animals_GGM    published:  999 it (Terminated - max iterations reached after 2.66 seconds.), |grad| 6.6e+00, gap 1.67, edges 125 -&gt; continued: 0 it (min_step), edges 125; best edges 22
animals_EGM    published:    1 it (Terminated - min stepsize reached after 2 iterations, 0.01 seconds.), |grad| 1.7e+01, gap 17.3, edges 140 -&gt; continued: 0 it (min_step), edges 140; best edges 0
animals_GGFM   published:  999 it (Terminated - max iterations reached after 1.87 seconds.), |grad| 2.5e+01, gap 36.6, edges 56 -&gt; continued: 172 it (min_step), edges 6; best edges 0
animals_EGFM   published:  999 it (Terminated - max iterations reached after 1.73 seconds.), |grad| 8.0e+01, gap 65.3, edges 67 -&gt; continued: 164 it (min_step), edges 2; best edges 0
gnss_GGM       published:  947 it (Terminated - min stepsize reached after 948 iterations, 1.37 seconds.), |grad| 1.5e+01, gap 5.6, edges 48 -&gt; continued: 0 it (min_step), edges 48; best edges 0
gnss_EGM       published:  984 it (Terminated - min stepsize reached after 985 iterations, 1.37 seconds.), |grad| 8.7e+00, gap 3.9, edges 65 -&gt; continued: 0 it (min_step), edges 65; best edges 0
gnss_GGFM      published:  370 it (Terminated - min stepsize reached after 371 iterations, 0.58 seconds.), |grad| 3.5e+00, gap 2.03, edges 51 -&gt; continued: 203 it (min_step), edges 33; best edges 0
gnss_EGFM      published:  999 it (Terminated - max iterations reached after 1.41 seconds.), |grad| 1.1e+01, gap 6.44, edges 45 -&gt; continued: 200 it (min_step), edges 0; best edges 0
</div>
</details>
<details class="exp-log">
<summary>stderr</summary>
<div class="exp-log-text">.venv/lib/python3.12/site-packages/numpy/linalg/_linalg.py:2366: RuntimeWarning: divide by zero encountered in slogdet
  sign, logdet = _umath_linalg.slogdet(a, signature=signature)
.venv/lib/python3.12/site-packages/numpy/linalg/_linalg.py:2366: RuntimeWarning: overflow encountered in slogdet
  sign, logdet = _umath_linalg.slogdet(a, signature=signature)
.venv/lib/python3.12/site-packages/numpy/linalg/_linalg.py:2366: RuntimeWarning: invalid value encountered in slogdet
  sign, logdet = _umath_linalg.slogdet(a, signature=signature)
</div>
</details>
</div>

## Config

`3-learning/experiments/learning_graph_convergence.yaml`

<a class="back-link" href="../../chapters/3-learning/">← All experiments in 3 · Learning</a>
