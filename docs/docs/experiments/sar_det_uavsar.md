<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/2-detection/">2 · Detection</a>
<span class="sep">/</span>
<span class="here">sar_det_uavsar</span>
</nav>

# sar_det_uavsar

Change-detection maps on the UAVSAR SDelta_28518_02 series — offline Gaussian vs robust GLRT on the full scene, and offline vs online (unstructured and Kronecker) on a 200x200 zone with the series replayed up to T=680

**Tags:** `detection`  `online`  `kronecker`  `real-data`  `SAR`

## Run

```sh
bash 2-detection/sar_experiments/compute_detection_real_data/uavsar_maps.sh
```

<span class="marginnote">
  <span class="mn-label">Run · scenes-enligne</span>
  <code>16 commands, listed below</code><br>
  <span class="mn-date">147a8ce · 2026-12-10</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · depart-enligne</span>
  <code>8 commands, listed below</code><br>
  <span class="mn-date">ea057bd + uncommitted changes · 2026-12-10</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · enligne-uavsar</span>
  <code>12 commands, listed below</code><br>
  <span class="mn-date">147a8ce · 2026-12-10</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · serie-uavsar</span>
  <code>1 command, listed below</code><br>
  <span class="mn-date">d57bf6c · 2026-12-09</span>
</span>
<span class="marginnote">
  <span class="mn-label">Run · cartes-uavsar</span>
  <code>2 commands, listed below</code><br>
  <span class="mn-date">8727b4a + uncommitted changes · 2026-12-09</span>
</span>


<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/2-detection/sar_experiments/compute_detection_real_data/uavsar_maps.sh" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">55 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">2-detection/sar_experiments/compute_detection_real_data/uavsar_maps.sh</p>
<div class="highlight"><pre><span></span><span class="ch">#!/usr/bin/env bash</span>
<span class="c1"># Cartes de détection sur la série UAVSAR SDelta_28518_02 (segment 1), telles</span>
<span class="c1"># que tracées au chapitre détection du mémoire (run du 2026-12-09, torch-cuda).</span>
<span class="c1">#</span>
<span class="c1">#  A. scène entière 500x800, 68 dates, p=3 : trvg gaussien et robuste hors ligne ;</span>
<span class="c1">#  B. zone 200x200 (lignes 150-350, colonnes 300-500), ondelettes (p=12),</span>
<span class="c1">#     série rejouée en palindrome x1, x5, x10 (T = 68, 340, 680) : robuste et</span>
<span class="c1">#     Kronecker, hors ligne et en ligne.</span>
<span class="c1">#</span>
<span class="c1"># L&#39;estimée sous H1 du robuste en ligne est menée à 30 itérations : à 5, elle</span>
<span class="c1"># reste loin du maximum de vraisemblance en dimension 12 et la statistique</span>
<span class="c1"># devient négative.</span>
<span class="c1">#</span>
<span class="c1"># Usage : bash uavsar_maps.sh [--storage_path DIR] [--backend torch-cuda]</span>
<span class="nb">set</span> <span class="o">-</span><span class="n">uo</span> <span class="n">pipefail</span>

<span class="n">SCRIPT_DIR</span><span class="o">=</span><span class="s2">&quot;$(cd &quot;</span><span class="err">$</span><span class="p">(</span><span class="n">dirname</span> <span class="s2">&quot;$</span><span class="si">{BASH_SOURCE[0]}</span><span class="s2">&quot;</span><span class="p">)</span><span class="s2">&quot; &amp;&amp; pwd)&quot;</span>
<span class="n">DATA_DIR</span><span class="o">=</span><span class="s2">&quot;$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/../../data/SAR&quot;</span>
<span class="n">OUT</span><span class="o">=</span><span class="s2">&quot;$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/uavsar_results&quot;</span>
<span class="n">BACKEND</span><span class="o">=</span><span class="s2">&quot;torch-cuda&quot;</span>
<span class="k">while</span> <span class="p">[[</span> <span class="err">$</span><span class="c1"># -gt 0 ]]; do</span>
  <span class="k">case</span> <span class="s2">&quot;$1&quot;</span> <span class="ow">in</span>
    <span class="o">--</span><span class="n">storage_path</span><span class="o">|--</span><span class="n">storage</span><span class="o">-</span><span class="n">path</span><span class="p">)</span> <span class="n">OUT</span><span class="o">=</span><span class="s2">&quot;$2&quot;</span><span class="p">;</span> <span class="n">shift</span> <span class="mi">2</span> <span class="p">;;</span>
    <span class="o">--</span><span class="n">backend</span><span class="p">)</span> <span class="n">BACKEND</span><span class="o">=</span><span class="s2">&quot;$2&quot;</span><span class="p">;</span> <span class="n">shift</span> <span class="mi">2</span> <span class="p">;;</span>
    <span class="o">*</span><span class="p">)</span> <span class="n">shift</span> <span class="p">;;</span>
  <span class="n">esac</span>
<span class="n">done</span>
<span class="n">COM</span><span class="o">=</span><span class="p">(</span><span class="o">--</span><span class="n">window</span><span class="o">-</span><span class="n">size</span> <span class="mi">7</span> <span class="o">--</span><span class="n">backend</span> <span class="s2">&quot;$BACKEND&quot;</span> <span class="o">--</span><span class="n">quiet</span><span class="p">)</span>

<span class="c1"># Zone 200x200, au format attendu par load_sits (fichier + variante time_first)</span>
<span class="k">if</span> <span class="p">[[</span> <span class="err">!</span> <span class="o">-</span><span class="n">f</span> <span class="s2">&quot;$DATA_DIR/scene4_uav200_time_first.npy&quot;</span> <span class="p">]];</span> <span class="n">then</span>
  <span class="n">uv</span> <span class="n">run</span> <span class="n">python</span> <span class="o">-</span> <span class="s2">&quot;$DATA_DIR&quot;</span> <span class="o">&lt;&lt;</span><span class="s1">&#39;PY&#39;</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">sys</span><span class="o">,</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="n">d</span> <span class="o">=</span> <span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="p">[</span><span class="mi">1</span><span class="p">]</span> <span class="o">+</span> <span class="s2">&quot;/&quot;</span>
<span class="n">a</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">load</span><span class="p">(</span><span class="n">d</span> <span class="o">+</span> <span class="s2">&quot;Scene4_cropped.npy&quot;</span><span class="p">,</span> <span class="n">mmap_mode</span><span class="o">=</span><span class="s2">&quot;r&quot;</span><span class="p">)</span>
<span class="n">c</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">ascontiguousarray</span><span class="p">(</span><span class="n">a</span><span class="p">[</span><span class="mi">150</span><span class="p">:</span><span class="mi">350</span><span class="p">,</span> <span class="mi">300</span><span class="p">:</span><span class="mi">500</span><span class="p">])</span>
<span class="n">np</span><span class="o">.</span><span class="n">save</span><span class="p">(</span><span class="n">d</span> <span class="o">+</span> <span class="s2">&quot;scene4_uav200.npy&quot;</span><span class="p">,</span> <span class="n">c</span><span class="p">)</span>
<span class="n">np</span><span class="o">.</span><span class="n">save</span><span class="p">(</span><span class="n">d</span> <span class="o">+</span> <span class="s2">&quot;scene4_uav200_time_first.npy&quot;</span><span class="p">,</span> <span class="n">np</span><span class="o">.</span><span class="n">ascontiguousarray</span><span class="p">(</span><span class="n">c</span><span class="o">.</span><span class="n">transpose</span><span class="p">(</span><span class="mi">3</span><span class="p">,</span> <span class="mi">0</span><span class="p">,</span> <span class="mi">1</span><span class="p">,</span> <span class="mi">2</span><span class="p">)))</span>
<span class="n">PY</span>
<span class="n">fi</span>

<span class="c1"># A. scène entière</span>
<span class="k">for</span> <span class="n">det</span> <span class="ow">in</span> <span class="n">gaussian</span> <span class="n">dcg</span><span class="p">;</span> <span class="n">do</span>
  <span class="n">uv</span> <span class="n">run</span> <span class="s2">&quot;$SCRIPT_DIR/offline_$det.py&quot;</span> <span class="o">--</span><span class="n">data</span><span class="o">-</span><span class="n">path</span> <span class="s2">&quot;$DATA_DIR/Scene4_cropped.npy&quot;</span> <span class="s2">&quot;$</span><span class="si">{COM[@]}</span><span class="s2">&quot;</span> \
    <span class="o">--</span><span class="n">export</span><span class="o">-</span><span class="n">path</span> <span class="s2">&quot;$OUT/full&quot;</span>
<span class="n">done</span>

<span class="c1"># B. zone 200x200, hors ligne / en ligne</span>
<span class="k">for</span> <span class="n">rep</span> <span class="ow">in</span> <span class="mi">1</span> <span class="mi">5</span> <span class="mi">10</span><span class="p">;</span> <span class="n">do</span>
  <span class="n">D</span><span class="o">=</span><span class="p">(</span><span class="o">--</span><span class="n">data</span><span class="o">-</span><span class="n">path</span> <span class="s2">&quot;$DATA_DIR/scene4_uav200.npy&quot;</span> <span class="o">--</span><span class="n">wavelet</span> <span class="o">--</span><span class="n">repeat</span><span class="o">-</span><span class="n">times</span> <span class="s2">&quot;$rep&quot;</span> <span class="s2">&quot;$</span><span class="si">{COM[@]}</span><span class="s2">&quot;</span> <span class="o">--</span><span class="n">export</span><span class="o">-</span><span class="n">path</span> <span class="s2">&quot;$OUT/rep$rep&quot;</span><span class="p">)</span>
  <span class="n">uv</span> <span class="n">run</span> <span class="s2">&quot;$SCRIPT_DIR/offline_dcg.py&quot;</span> <span class="s2">&quot;$</span><span class="si">{D[@]}</span><span class="s2">&quot;</span>
  <span class="n">uv</span> <span class="n">run</span> <span class="s2">&quot;$SCRIPT_DIR/offline_kronecker.py&quot;</span> <span class="s2">&quot;$</span><span class="si">{D[@]}</span><span class="s2">&quot;</span>
  <span class="n">uv</span> <span class="n">run</span> <span class="s2">&quot;$SCRIPT_DIR/online_dcg.py&quot;</span> <span class="s2">&quot;$</span><span class="si">{D[@]}</span><span class="s2">&quot;</span> <span class="o">--</span><span class="nb">iter</span><span class="o">-</span><span class="nb">max</span> <span class="mi">30</span>
  <span class="n">uv</span> <span class="n">run</span> <span class="s2">&quot;$SCRIPT_DIR/online_kronecker.py&quot;</span> <span class="s2">&quot;$</span><span class="si">{D[@]}</span><span class="s2">&quot;</span>
<span class="n">done</span>
</pre></div>

</div>
</details>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sar_det_uavsar.cartes.json" data-title="sar_det_uavsar — cartes"></div>
<details class="exp-params">
<summary>commands · scenes-enligne (16)</summary>
<div class="exp-log-text"># commit ba71255
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
# commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 59f98aa
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001</div>
</details>
<details class="exp-params">
<summary>commands · depart-enligne (8)</summary>
<div class="exp-log-text"># commit ea057bd + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm</div>
</details>
<details class="exp-params">
<summary>commands · enligne-uavsar (12)</summary>
<div class="exp-log-text"># commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
# commit a6c4b1b
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0</div>
</details>
<details class="exp-params" open>
<summary>commands · serie-uavsar (1)</summary>
<div class="exp-log-text"># commit d57bf6c
uv run python 2-detection/sar_experiments/compute_detection_real_data/pauli_series.py &lt;data&gt;/Scene4_cropped.npy 12</div>
</details>
<details class="exp-params" open>
<summary>commands · cartes-uavsar (2)</summary>
<div class="exp-log-text"># commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_gaussian.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sar_det_uavsar.depart.json" data-title="sar_det_uavsar — depart"></div>
<details class="exp-params">
<summary>commands · scenes-enligne (16)</summary>
<div class="exp-log-text"># commit ba71255
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
# commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 59f98aa
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001</div>
</details>
<details class="exp-params">
<summary>commands · depart-enligne (8)</summary>
<div class="exp-log-text"># commit ea057bd + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm</div>
</details>
<details class="exp-params">
<summary>commands · enligne-uavsar (12)</summary>
<div class="exp-log-text"># commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
# commit a6c4b1b
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0</div>
</details>
<details class="exp-params" open>
<summary>commands · serie-uavsar (1)</summary>
<div class="exp-log-text"># commit d57bf6c
uv run python 2-detection/sar_experiments/compute_detection_real_data/pauli_series.py &lt;data&gt;/Scene4_cropped.npy 12</div>
</details>
<details class="exp-params" open>
<summary>commands · cartes-uavsar (2)</summary>
<div class="exp-log-text"># commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_gaussian.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sar_det_uavsar.enligne.json" data-title="sar_det_uavsar — enligne"></div>
<details class="exp-params">
<summary>commands · scenes-enligne (16)</summary>
<div class="exp-log-text"># commit ba71255
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
# commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 59f98aa
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001</div>
</details>
<details class="exp-params">
<summary>commands · depart-enligne (8)</summary>
<div class="exp-log-text"># commit ea057bd + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm</div>
</details>
<details class="exp-params">
<summary>commands · enligne-uavsar (12)</summary>
<div class="exp-log-text"># commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
# commit a6c4b1b
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0</div>
</details>
<details class="exp-params" open>
<summary>commands · serie-uavsar (1)</summary>
<div class="exp-log-text"># commit d57bf6c
uv run python 2-detection/sar_experiments/compute_detection_real_data/pauli_series.py &lt;data&gt;/Scene4_cropped.npy 12</div>
</details>
<details class="exp-params" open>
<summary>commands · cartes-uavsar (2)</summary>
<div class="exp-log-text"># commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_gaussian.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sar_det_uavsar.scenes.json" data-title="sar_det_uavsar — scenes"></div>
<details class="exp-params">
<summary>commands · scenes-enligne (16)</summary>
<div class="exp-log-text"># commit ba71255
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
# commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 59f98aa
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001</div>
</details>
<details class="exp-params">
<summary>commands · depart-enligne (8)</summary>
<div class="exp-log-text"># commit ea057bd + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm</div>
</details>
<details class="exp-params">
<summary>commands · enligne-uavsar (12)</summary>
<div class="exp-log-text"># commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
# commit a6c4b1b
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0</div>
</details>
<details class="exp-params" open>
<summary>commands · serie-uavsar (1)</summary>
<div class="exp-log-text"># commit d57bf6c
uv run python 2-detection/sar_experiments/compute_detection_real_data/pauli_series.py &lt;data&gt;/Scene4_cropped.npy 12</div>
</details>
<details class="exp-params" open>
<summary>commands · cartes-uavsar (2)</summary>
<div class="exp-log-text"># commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_gaussian.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1</div>
</details>
</div>

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sar_det_uavsar.serie.json" data-title="sar_det_uavsar — serie"></div>
<details class="exp-params">
<summary>commands · scenes-enligne (16)</summary>
<div class="exp-log-text"># commit ba71255
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
# commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 59f98aa
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene1.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path &lt;data&gt;/scene2.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001</div>
</details>
<details class="exp-params">
<summary>commands · depart-enligne (8)</summary>
<div class="exp-log-text"># commit ea057bd + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene2.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode identity
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-mps --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0 --init-mode mm</div>
</details>
<details class="exp-params">
<summary>commands · enligne-uavsar (12)</summary>
<div class="exp-log-text"># commit 147a8ce
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_dcg.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 30 --tol 1e-08 --step-rule armijo --alpha-0 1.0
# commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_kronecker.py --data-path 2-detection/data/SAR/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001
# commit a6c4b1b
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 10 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0
uv run python 2-detection/sar_experiments/compute_detection_real_data/online_kronecker.py --data-path &lt;data&gt;/scene4_uav200.npy --window-size 7 --backend torch-cuda --wavelet --wavelet-R 2 --wavelet-L 2 --repeat-times 5 --iter-max 5 --tol 0.0001 --step-rule armijo --alpha-0 1.0</div>
</details>
<details class="exp-params" open>
<summary>commands · serie-uavsar (1)</summary>
<div class="exp-log-text"># commit d57bf6c
uv run python 2-detection/sar_experiments/compute_detection_real_data/pauli_series.py &lt;data&gt;/Scene4_cropped.npy 12</div>
</details>
<details class="exp-params" open>
<summary>commands · cartes-uavsar (2)</summary>
<div class="exp-log-text"># commit 8727b4a + uncommitted changes
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_dcg.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1 --iter-max 10 --iteration-chunk 4096
uv run python 2-detection/sar_experiments/compute_detection_real_data/offline_gaussian.py --data-path 2-detection/data/SAR/Scene4_cropped.npy --window-size 7 --backend torch-cuda --wavelet-R 2 --wavelet-L 2 --repeat-times 1</div>
</details>
</div>

## Config

`2-detection/experiments/sar/sar_det_uavsar.yaml`

<a class="back-link" href="../../chapters/2-detection/">← All experiments in 2 · Detection</a>
