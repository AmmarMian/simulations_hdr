<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/2-detection/">2 · Detection</a>
<span class="sep">/</span>
<span class="here">sar_bench_online_time</span>
</nav>

# sar_bench_online_time

Time benchmark for online Gaussian, DCG and Kronecker detectors (CPU + GPU)

**Tags:** `benchmark`  `time`  `online`  `SAR`

## Run

```sh
bash 2-detection/sar_experiments/benchmarks/time_benchmark_online.sh
```

<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/2-detection/sar_experiments/benchmarks/time_benchmark_online.sh" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">176 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">2-detection/sar_experiments/benchmarks/time_benchmark_online.sh</p>
<div class="highlight"><pre><span></span><span class="ch">#!/usr/bin/env bash</span>
<span class="c1"># Benchmark of the online detection scripts using hyperfine, same grid, data,</span>
<span class="c1"># splittings and hyperfine settings as time_benchmark.sh (offline).</span>
<span class="c1"># Grid: {cpu, gpu} x {gaussian, dcg} x {no_wavelet, wavelet}</span>
<span class="c1"># Results saved as JSON per cell, aggregated to CSV, bar chart generated at end.</span>

<span class="nb">set</span> <span class="o">-</span><span class="n">euo</span> <span class="n">pipefail</span>

<span class="n">SCRIPT_DIR</span><span class="o">=</span><span class="s2">&quot;$(cd &quot;</span><span class="err">$</span><span class="p">(</span><span class="n">dirname</span> <span class="s2">&quot;$</span><span class="si">{BASH_SOURCE[0]}</span><span class="s2">&quot;</span><span class="p">)</span><span class="s2">&quot; &amp;&amp; pwd)&quot;</span>
<span class="c1"># Scene 1 (2360x600, 4 dates) ; SAR_BENCH_DATA pour un recadrage (run du 2026-12-09 : 1200 premieres lignes, scene1_crop1200.npy).</span>
<span class="n">DATA</span><span class="o">=</span><span class="s2">&quot;${SAR_BENCH_DATA:-$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/../../data/SAR/scene1.npy}&quot;</span>
<span class="n">WINDOW_SIZE</span><span class="o">=</span><span class="mi">7</span>
<span class="n">RESULTS_DIR</span><span class="o">=</span><span class="s2">&quot;$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/benchmark_online_results&quot;</span>
<span class="n">RUNS</span><span class="o">=</span><span class="mi">10</span>
<span class="n">WARMUP</span><span class="o">=</span><span class="mi">5</span>

<span class="c1"># Parse --storage_path / --storage-path from CLI args (qanat passes this).</span>
<span class="k">while</span> <span class="p">[[</span> <span class="err">$</span><span class="c1"># -gt 0 ]]; do</span>
  <span class="k">case</span> <span class="s2">&quot;$1&quot;</span> <span class="ow">in</span>
    <span class="o">--</span><span class="n">storage_path</span><span class="o">|--</span><span class="n">storage</span><span class="o">-</span><span class="n">path</span><span class="p">)</span> <span class="n">RESULTS_DIR</span><span class="o">=</span><span class="s2">&quot;$2&quot;</span><span class="p">;</span> <span class="n">shift</span> <span class="mi">2</span> <span class="p">;;</span>
    <span class="o">*</span><span class="p">)</span> <span class="n">shift</span> <span class="p">;;</span>
  <span class="n">esac</span>
<span class="n">done</span>

<span class="n">mkdir</span> <span class="o">-</span><span class="n">p</span> <span class="s2">&quot;$RESULTS_DIR&quot;</span>

<span class="n">SCRIPT_GAUSSIAN</span><span class="o">=</span><span class="s2">&quot;$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/../compute_detection_real_data/online_gaussian.py&quot;</span>
<span class="n">SCRIPT_DCG</span><span class="o">=</span><span class="s2">&quot;$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/../compute_detection_real_data/online_dcg.py&quot;</span>
<span class="n">SCRIPT_KRONECKER</span><span class="o">=</span><span class="s2">&quot;$</span><span class="si">{SCRIPT_DIR}</span><span class="s2">/../compute_detection_real_data/online_kronecker.py&quot;</span>

<span class="n">TOTAL</span><span class="o">=</span><span class="mi">10</span>
<span class="n">CURRENT</span><span class="o">=</span><span class="mi">0</span>

<span class="n">run_benchmark</span><span class="p">()</span> <span class="p">{</span>
  <span class="n">local</span> <span class="n">label</span><span class="o">=</span><span class="s2">&quot;$1&quot;</span>
  <span class="n">local</span> <span class="n">cmd</span><span class="o">=</span><span class="s2">&quot;$2&quot;</span>
  <span class="n">CURRENT</span><span class="o">=</span><span class="err">$</span><span class="p">((</span><span class="n">CURRENT</span> <span class="o">+</span> <span class="mi">1</span><span class="p">))</span>
  <span class="n">echo</span> <span class="s2">&quot;&quot;</span>
  <span class="n">echo</span> <span class="s2">&quot;[$CURRENT/$TOTAL] === $label ===&quot;</span>
  <span class="n">hyperfine</span> \
    <span class="o">--</span><span class="n">runs</span> <span class="s2">&quot;$RUNS&quot;</span> \
    <span class="o">--</span><span class="n">warmup</span> <span class="s2">&quot;$WARMUP&quot;</span> \
    <span class="o">--</span><span class="n">export</span><span class="o">-</span><span class="n">json</span> <span class="s2">&quot;$</span><span class="si">{RESULTS_DIR}</span><span class="s2">/$</span><span class="si">{label}</span><span class="s2">.json&quot;</span> \
    <span class="o">--</span><span class="n">show</span><span class="o">-</span><span class="n">output</span> \
    <span class="s2">&quot;$cmd&quot;</span>
<span class="p">}</span>

<span class="c1"># ---- CPU benchmarks ----------------------------------------------------------</span>
<span class="n">run_benchmark</span> <span class="s2">&quot;cpu_gaussian_no_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_GAUSSIAN}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cpu --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;cpu_gaussian_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_GAUSSIAN}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cpu --wavelet --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;cpu_dcg_no_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_DCG}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cpu --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;cpu_dcg_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_DCG}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cpu --wavelet --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;cpu_kronecker_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_KRONECKER}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cpu --wavelet --no-export --quiet&quot;</span>

<span class="c1"># ---- GPU benchmarks ----------------------------------------------------------</span>
<span class="n">run_benchmark</span> <span class="s2">&quot;gpu_gaussian_no_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_GAUSSIAN}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cuda --splitting &#39;(1,1)&#39; --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;gpu_gaussian_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_GAUSSIAN}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cuda --wavelet --splitting &#39;(1,1)&#39; --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;gpu_dcg_no_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_DCG}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cuda --splitting &#39;(3,3)&#39; --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;gpu_dcg_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_DCG}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cuda --wavelet --splitting &#39;(6,6)&#39; --no-export --quiet&quot;</span>

<span class="n">run_benchmark</span> <span class="s2">&quot;gpu_kronecker_wavelet&quot;</span> \
  <span class="s2">&quot;uv run $</span><span class="si">{SCRIPT_KRONECKER}</span><span class="s2"> --data-path $</span><span class="si">{DATA}</span><span class="s2"> --window-size $</span><span class="si">{WINDOW_SIZE}</span><span class="s2"> --backend torch-cuda --wavelet --splitting &#39;(6,6)&#39; --no-export --quiet&quot;</span>

<span class="n">echo</span> <span class="s2">&quot;&quot;</span>
<span class="n">echo</span> <span class="s2">&quot;All benchmarks done. Aggregating results and generating chart...&quot;</span>

<span class="n">uv</span> <span class="n">run</span> <span class="o">-</span> <span class="s2">&quot;$RESULTS_DIR&quot;</span> <span class="o">&lt;&lt;</span><span class="s1">&#39;EOF&#39;</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">sys</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">json</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">csv</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">pathlib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Path</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">numpy</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">np</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">matplotlib.pyplot</span><span class="w"> </span><span class="k">as</span><span class="w"> </span><span class="nn">plt</span>

<span class="n">results_dir</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="p">[</span><span class="mi">1</span><span class="p">])</span>

<span class="n">labels</span> <span class="o">=</span> <span class="p">[</span>
    <span class="s2">&quot;cpu_gaussian_no_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;cpu_gaussian_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;cpu_dcg_no_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;cpu_dcg_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;gpu_gaussian_no_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;gpu_gaussian_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;gpu_dcg_no_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;gpu_dcg_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;cpu_kronecker_wavelet&quot;</span><span class="p">,</span>
    <span class="s2">&quot;gpu_kronecker_wavelet&quot;</span><span class="p">,</span>
<span class="p">]</span>

<span class="n">rows</span> <span class="o">=</span> <span class="p">[]</span>
<span class="k">for</span> <span class="n">label</span> <span class="ow">in</span> <span class="n">labels</span><span class="p">:</span>
    <span class="n">json_path</span> <span class="o">=</span> <span class="n">results_dir</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">label</span><span class="si">}</span><span class="s2">.json&quot;</span>
    <span class="k">if</span> <span class="ow">not</span> <span class="n">json_path</span><span class="o">.</span><span class="n">exists</span><span class="p">()</span> <span class="ow">or</span> <span class="n">json_path</span><span class="o">.</span><span class="n">stat</span><span class="p">()</span><span class="o">.</span><span class="n">st_size</span> <span class="o">==</span> <span class="mi">0</span><span class="p">:</span>
        <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  WARNING: missing or empty </span><span class="si">{</span><span class="n">json_path</span><span class="si">}</span><span class="s2">, skipping.&quot;</span><span class="p">)</span>
        <span class="k">continue</span>
    <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">json_path</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
        <span class="n">data</span> <span class="o">=</span> <span class="n">json</span><span class="o">.</span><span class="n">load</span><span class="p">(</span><span class="n">f</span><span class="p">)</span>
    <span class="n">result</span> <span class="o">=</span> <span class="n">data</span><span class="p">[</span><span class="s2">&quot;results&quot;</span><span class="p">][</span><span class="mi">0</span><span class="p">]</span>
    <span class="n">mean</span> <span class="o">=</span> <span class="n">result</span><span class="p">[</span><span class="s2">&quot;mean&quot;</span><span class="p">]</span>
    <span class="n">std</span> <span class="o">=</span> <span class="n">result</span><span class="p">[</span><span class="s2">&quot;stddev&quot;</span><span class="p">]</span>
    <span class="n">rows</span><span class="o">.</span><span class="n">append</span><span class="p">({</span><span class="s2">&quot;label&quot;</span><span class="p">:</span> <span class="n">label</span><span class="p">,</span> <span class="s2">&quot;mean_s&quot;</span><span class="p">:</span> <span class="n">mean</span><span class="p">,</span> <span class="s2">&quot;std_s&quot;</span><span class="p">:</span> <span class="n">std</span><span class="p">})</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  </span><span class="si">{</span><span class="n">label</span><span class="si">}</span><span class="s2">: </span><span class="si">{</span><span class="n">mean</span><span class="si">:</span><span class="s2">.2f</span><span class="si">}</span><span class="s2"> +/- </span><span class="si">{</span><span class="n">std</span><span class="si">:</span><span class="s2">.2f</span><span class="si">}</span><span class="s2"> s&quot;</span><span class="p">)</span>

<span class="c1"># Write CSV</span>
<span class="n">csv_path</span> <span class="o">=</span> <span class="n">results_dir</span> <span class="o">/</span> <span class="s2">&quot;benchmark_summary.csv&quot;</span>
<span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">csv_path</span><span class="p">,</span> <span class="s2">&quot;w&quot;</span><span class="p">,</span> <span class="n">newline</span><span class="o">=</span><span class="s2">&quot;&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
    <span class="n">writer</span> <span class="o">=</span> <span class="n">csv</span><span class="o">.</span><span class="n">DictWriter</span><span class="p">(</span><span class="n">f</span><span class="p">,</span> <span class="n">fieldnames</span><span class="o">=</span><span class="p">[</span><span class="s2">&quot;label&quot;</span><span class="p">,</span> <span class="s2">&quot;mean_s&quot;</span><span class="p">,</span> <span class="s2">&quot;std_s&quot;</span><span class="p">])</span>
    <span class="n">writer</span><span class="o">.</span><span class="n">writeheader</span><span class="p">()</span>
    <span class="n">writer</span><span class="o">.</span><span class="n">writerows</span><span class="p">(</span><span class="n">rows</span><span class="p">)</span>
<span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="se">\n</span><span class="s2">CSV saved to </span><span class="si">{</span><span class="n">csv_path</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

<span class="kn">from</span><span class="w"> </span><span class="nn">matplotlib.patches</span><span class="w"> </span><span class="kn">import</span> <span class="n">Patch</span>

<span class="k">def</span><span class="w"> </span><span class="nf">make_chart</span><span class="p">(</span><span class="n">rows</span><span class="p">,</span> <span class="n">detector_name</span><span class="p">,</span> <span class="n">results_dir</span><span class="p">):</span>
    <span class="k">if</span> <span class="ow">not</span> <span class="n">rows</span><span class="p">:</span>
        <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;  No data for </span><span class="si">{</span><span class="n">detector_name</span><span class="si">}</span><span class="s2">, skipping chart.&quot;</span><span class="p">)</span>
        <span class="k">return</span>
    <span class="n">fig</span><span class="p">,</span> <span class="n">ax</span> <span class="o">=</span> <span class="n">plt</span><span class="o">.</span><span class="n">subplots</span><span class="p">(</span><span class="n">figsize</span><span class="o">=</span><span class="p">(</span><span class="mi">8</span><span class="p">,</span> <span class="mi">5</span><span class="p">))</span>
    <span class="n">x</span> <span class="o">=</span> <span class="n">np</span><span class="o">.</span><span class="n">arange</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">rows</span><span class="p">))</span>
    <span class="n">means</span> <span class="o">=</span> <span class="p">[</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;mean_s&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">]</span>
    <span class="n">stds</span>  <span class="o">=</span> <span class="p">[</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;std_s&quot;</span><span class="p">]</span>  <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">]</span>
    <span class="n">tick_labels</span> <span class="o">=</span> <span class="p">[</span><span class="n">r</span><span class="p">[</span><span class="s2">&quot;label&quot;</span><span class="p">]</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">]</span>
    <span class="n">colors</span> <span class="o">=</span> <span class="p">[</span><span class="s2">&quot;steelblue&quot;</span> <span class="k">if</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;label&quot;</span><span class="p">]</span><span class="o">.</span><span class="n">startswith</span><span class="p">(</span><span class="s2">&quot;cpu&quot;</span><span class="p">)</span> <span class="k">else</span> <span class="s2">&quot;darkorange&quot;</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span><span class="p">]</span>

    <span class="n">ax</span><span class="o">.</span><span class="n">bar</span><span class="p">(</span><span class="n">x</span><span class="p">,</span> <span class="n">means</span><span class="p">,</span> <span class="n">yerr</span><span class="o">=</span><span class="n">stds</span><span class="p">,</span> <span class="n">capsize</span><span class="o">=</span><span class="mi">4</span><span class="p">,</span> <span class="n">color</span><span class="o">=</span><span class="n">colors</span><span class="p">,</span> <span class="n">edgecolor</span><span class="o">=</span><span class="s2">&quot;black&quot;</span><span class="p">,</span> <span class="n">linewidth</span><span class="o">=</span><span class="mf">0.6</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_xticks</span><span class="p">(</span><span class="n">x</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_xticklabels</span><span class="p">(</span><span class="n">tick_labels</span><span class="p">,</span> <span class="n">rotation</span><span class="o">=</span><span class="mi">30</span><span class="p">,</span> <span class="n">ha</span><span class="o">=</span><span class="s2">&quot;right&quot;</span><span class="p">,</span> <span class="n">fontsize</span><span class="o">=</span><span class="mi">9</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_ylabel</span><span class="p">(</span><span class="s2">&quot;Time (s)&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">set_title</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">detector_name</span><span class="si">}</span><span class="s2"> detection time (mean +/- std)&quot;</span><span class="p">)</span>
    <span class="n">ax</span><span class="o">.</span><span class="n">legend</span><span class="p">(</span><span class="n">handles</span><span class="o">=</span><span class="p">[</span>
        <span class="n">Patch</span><span class="p">(</span><span class="n">color</span><span class="o">=</span><span class="s2">&quot;steelblue&quot;</span><span class="p">,</span>  <span class="n">label</span><span class="o">=</span><span class="s2">&quot;CPU&quot;</span><span class="p">),</span>
        <span class="n">Patch</span><span class="p">(</span><span class="n">color</span><span class="o">=</span><span class="s2">&quot;darkorange&quot;</span><span class="p">,</span> <span class="n">label</span><span class="o">=</span><span class="s2">&quot;GPU&quot;</span><span class="p">),</span>
    <span class="p">])</span>
    <span class="n">fig</span><span class="o">.</span><span class="n">tight_layout</span><span class="p">()</span>

    <span class="n">stem</span> <span class="o">=</span> <span class="sa">f</span><span class="s2">&quot;benchmark_</span><span class="si">{</span><span class="n">detector_name</span><span class="o">.</span><span class="n">lower</span><span class="p">()</span><span class="si">}</span><span class="s2">&quot;</span>
    <span class="n">png_path</span> <span class="o">=</span> <span class="n">results_dir</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">stem</span><span class="si">}</span><span class="s2">.png&quot;</span>
    <span class="n">fig</span><span class="o">.</span><span class="n">savefig</span><span class="p">(</span><span class="n">png_path</span><span class="p">,</span> <span class="n">dpi</span><span class="o">=</span><span class="mi">150</span><span class="p">)</span>
    <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;Chart saved to </span><span class="si">{</span><span class="n">png_path</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>

    <span class="k">try</span><span class="p">:</span>
        <span class="kn">import</span><span class="w"> </span><span class="nn">matplot2tikz</span>
        <span class="n">tex_path</span> <span class="o">=</span> <span class="n">results_dir</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">stem</span><span class="si">}</span><span class="s2">.tex&quot;</span>
        <span class="n">matplot2tikz</span><span class="o">.</span><span class="n">save</span><span class="p">(</span><span class="nb">str</span><span class="p">(</span><span class="n">tex_path</span><span class="p">))</span>
        <span class="nb">print</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;TikZ saved to </span><span class="si">{</span><span class="n">tex_path</span><span class="si">}</span><span class="s2">&quot;</span><span class="p">)</span>
    <span class="k">except</span> <span class="ne">ImportError</span><span class="p">:</span>
        <span class="nb">print</span><span class="p">(</span><span class="s2">&quot;  matplot2tikz not installed, skipping .tex export.&quot;</span><span class="p">)</span>

    <span class="n">plt</span><span class="o">.</span><span class="n">close</span><span class="p">(</span><span class="n">fig</span><span class="p">)</span>

<span class="n">gaussian_rows</span>  <span class="o">=</span> <span class="p">[</span><span class="n">r</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span> <span class="k">if</span> <span class="s2">&quot;gaussian&quot;</span>  <span class="ow">in</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;label&quot;</span><span class="p">]]</span>
<span class="n">dcg_rows</span>       <span class="o">=</span> <span class="p">[</span><span class="n">r</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span> <span class="k">if</span> <span class="s2">&quot;dcg&quot;</span>       <span class="ow">in</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;label&quot;</span><span class="p">]]</span>
<span class="n">kronecker_rows</span> <span class="o">=</span> <span class="p">[</span><span class="n">r</span> <span class="k">for</span> <span class="n">r</span> <span class="ow">in</span> <span class="n">rows</span> <span class="k">if</span> <span class="s2">&quot;kronecker&quot;</span> <span class="ow">in</span> <span class="n">r</span><span class="p">[</span><span class="s2">&quot;label&quot;</span><span class="p">]]</span>

<span class="n">make_chart</span><span class="p">(</span><span class="n">gaussian_rows</span><span class="p">,</span>  <span class="s2">&quot;Gaussian&quot;</span><span class="p">,</span>  <span class="n">results_dir</span><span class="p">)</span>
<span class="n">make_chart</span><span class="p">(</span><span class="n">dcg_rows</span><span class="p">,</span>       <span class="s2">&quot;DCG&quot;</span><span class="p">,</span>       <span class="n">results_dir</span><span class="p">)</span>
<span class="n">make_chart</span><span class="p">(</span><span class="n">kronecker_rows</span><span class="p">,</span> <span class="s2">&quot;Kronecker&quot;</span><span class="p">,</span> <span class="n">results_dir</span><span class="p">)</span>
<span class="n">EOF</span>

<span class="n">echo</span> <span class="s2">&quot;Done. Results in $</span><span class="si">{RESULTS_DIR}</span><span class="s2">/&quot;</span>
</pre></div>

</div>
</details>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/sar_bench_online_time.json" data-title="sar_bench_online_time"></div>
<details class="exp-params" open>
<summary>commands · sar_bench_online_time (1)</summary>
<div class="exp-log-text"># commit 4781012
SAR_BENCH_DATA=&lt;data&gt;/scene1_crop1200.npy bash 2-detection/sar_experiments/benchmarks/time_benchmark_online.sh</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">… (truncated) …
. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
  Time (mean ± σ):     452.577 s ±  2.211 s    [User: 5363.608 s, System: 1694.554 s]
  Range (min … max):   449.384 s … 456.048 s    10 runs
 

[4/10] === cpu_dcg_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_dcg.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cpu --wavelet --no-export --quiet
  Time (mean ± σ):     748.394 s ±  1.985 s    [User: 6941.565 s, System: 2105.785 s]
  Range (min … max):   743.983 s … 751.485 s    10 runs
 

[5/10] === cpu_kronecker_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cpu --wavelet --no-export --quiet
  Time (mean ± σ):     72.942 s ±  0.351 s    [User: 631.358 s, System: 218.464 s]
  Range (min … max):   72.457 s … 73.435 s    10 runs
 

[6/10] === gpu_gaussian_no_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_gaussian.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cuda --splitting &#x27;(1,1)&#x27; --no-export --quiet
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
hdrlib/core/devices.py:223: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:208.)
  t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(to_numpy(x)))
  Time (mean ± σ):      1.480 s ±  0.014 s    [User: 3.229 s, System: 0.346 s]
  Range (min … max):    1.459 s …  1.510 s    10 runs
 

[7/10] === gpu_gaussian_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_gaussian.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cuda --wavelet --splitting &#x27;(1,1)&#x27; --no-export --quiet
  Time (mean ± σ):      2.350 s ±  0.046 s    [User: 3.855 s, System: 0.583 s]
  Range (min … max):    2.302 s …  2.439 s    10 runs
 

[8/10] === gpu_dcg_no_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_dcg.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cuda --splitting &#x27;(3,3)&#x27; --no-export --quiet
  Time (mean ± σ):     78.141 s ±  0.019 s    [User: 79.501 s, System: 0.785 s]
  Range (min … max):   78.122 s … 78.176 s    10 runs
 

[9/10] === gpu_dcg_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_dcg.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cuda --wavelet --splitting &#x27;(6,6)&#x27; --no-export --quiet
  Time (mean ± σ):     60.007 s ±  0.037 s    [User: 60.319 s, System: 1.819 s]
  Range (min … max):   59.943 s … 60.077 s    10 runs
 

[10/10] === gpu_kronecker_wavelet ===
Benchmark 1: uv run 2-detection/sar_experiments/benchmarks/../compute_detection_real_data/online_kronecker.py --data-path 2-detection/data/SAR/scene1_crop1200.npy --window-size 7 --backend torch-cuda --wavelet --splitting &#x27;(6,6)&#x27; --no-export --quiet
  Time (mean ± σ):     24.664 s ±  0.072 s    [User: 24.579 s, System: 2.185 s]
  Range (min … max):   24.565 s … 24.789 s    10 runs
 

All benchmarks done. Aggregating results and generating chart...
  cpu_gaussian_no_wavelet: 2.15 +/- 0.02 s
  cpu_gaussian_wavelet: 3.26 +/- 0.06 s
  cpu_dcg_no_wavelet: 452.58 +/- 2.21 s
  cpu_dcg_wavelet: 748.39 +/- 1.98 s
  gpu_gaussian_no_wavelet: 1.48 +/- 0.01 s
  gpu_gaussian_wavelet: 2.35 +/- 0.05 s
  gpu_dcg_no_wavelet: 78.14 +/- 0.02 s
  gpu_dcg_wavelet: 60.01 +/- 0.04 s
  cpu_kronecker_wavelet: 72.94 +/- 0.35 s
  gpu_kronecker_wavelet: 24.66 +/- 0.07 s

CSV saved to results/bench_20261211/time_online/benchmark_summary.csv
Chart saved to results/bench_20261211/time_online/benchmark_gaussian.png
TikZ saved to results/bench_20261211/time_online/benchmark_gaussian.tex
Chart saved to results/bench_20261211/time_online/benchmark_dcg.png
TikZ saved to results/bench_20261211/time_online/benchmark_dcg.tex
Chart saved to results/bench_20261211/time_online/benchmark_kronecker.png
TikZ saved to results/bench_20261211/time_online/benchmark_kronecker.tex
Done. Results in results/bench_20261211/time_online/
</div>
</details>
</div>

## Config

`2-detection/experiments/sar/sar_bench_online_time.yaml`

<a class="back-link" href="../../chapters/2-detection/">← All experiments in 2 · Detection</a>
