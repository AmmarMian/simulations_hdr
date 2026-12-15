<nav class="crumbs" aria-label="Breadcrumb">
<a href="../../experiments-overview/">Experiments</a>
<span class="sep">/</span>
<a href="../../chapters/4-deeplearning/">4 · Deep Learning</a>
<span class="sep">/</span>
<span class="here">spdnet_federated</span>
</nav>

# spdnet_federated

Test F1 score along the communication rounds in federated learning of SPDnet on EEG (FedSPDnet, EUSIPCO 2026), read back from the article's figures

**Tags:** `deeplearning`  `spdnet`  `federated`  `eeg`

## Run

```sh
uv run python 4-deeplearning/fedspdnet_figures/extract.py <convergence_figure.tex> <out dir>
```

<div class="src-bar">
<a class="src-btn" href="https://github.com/AmmarMian/simulations_hdr/blob/main/4-deeplearning/fedspdnet_figures/extract.py" target="_blank" rel="noopener"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.42 7.42 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span>View on GitHub</span></a>
</div>
<details class="src-view">
<summary><span class="src-btn"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg><span>Source code</span><span class="param-alias">48 lines</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg></span></summary>
<div class="src-body">
<p class="src-path">4-deeplearning/fedspdnet_figures/extract.py</p>
<div class="highlight"><pre><span></span><span class="ch">#!/usr/bin/env python</span>
<span class="sd">&quot;&quot;&quot;Convergence curves of the FedSPDnet article (EUSIPCO 2026), read back from its TikZ source.</span>

<span class="sd">    uv run python 4-deeplearning/fedspdnet_figures/extract.py &lt;convergence_figure.tex&gt; &lt;out dir&gt;</span>

<span class="sd">One table per data set and participation rate: communication round, then the</span>
<span class="sd">mean, mean - sd and mean + sd over ten seeds of the test F1 score of each</span>
<span class="sd">method. Values plotted in the article, not recomputed. The horizontal offset of</span>
<span class="sd">1.5 rounds that the article gives to ProjAvg and RLAvg is removed.</span>
<span class="sd">&quot;&quot;&quot;</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">re</span>
<span class="kn">import</span><span class="w"> </span><span class="nn">sys</span>
<span class="kn">from</span><span class="w"> </span><span class="nn">pathlib</span><span class="w"> </span><span class="kn">import</span> <span class="n">Path</span>

<span class="n">source</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="p">[</span><span class="mi">1</span><span class="p">])</span>
<span class="n">out</span> <span class="o">=</span> <span class="n">Path</span><span class="p">(</span><span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="p">[</span><span class="mi">2</span><span class="p">]</span> <span class="k">if</span> <span class="nb">len</span><span class="p">(</span><span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="p">)</span> <span class="o">==</span> <span class="mi">3</span> <span class="k">else</span> <span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="p">[</span><span class="n">sys</span><span class="o">.</span><span class="n">argv</span><span class="o">.</span><span class="n">index</span><span class="p">(</span><span class="s2">&quot;--storage_path&quot;</span><span class="p">)</span> <span class="o">+</span> <span class="mi">1</span><span class="p">])</span>
<span class="n">COLOURS</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;eegnetcolor&quot;</span><span class="p">:</span> <span class="s2">&quot;eegnet&quot;</span><span class="p">,</span> <span class="s2">&quot;projavgcolor&quot;</span><span class="p">:</span> <span class="s2">&quot;projavg&quot;</span><span class="p">,</span> <span class="s2">&quot;rlavgcolor&quot;</span><span class="p">:</span> <span class="s2">&quot;rlavg&quot;</span><span class="p">}</span>
<span class="k">for</span> <span class="n">name</span><span class="p">,</span> <span class="n">figure</span> <span class="ow">in</span> <span class="nb">zip</span><span class="p">((</span><span class="s2">&quot;weibo&quot;</span><span class="p">,</span> <span class="s2">&quot;physionet&quot;</span><span class="p">),</span> <span class="n">source</span><span class="o">.</span><span class="n">read_text</span><span class="p">()</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;\begin</span><span class="si">{figure}</span><span class="s2">&quot;</span><span class="p">)[</span><span class="mi">1</span><span class="p">:]):</span>
    <span class="n">curves</span> <span class="o">=</span> <span class="p">{}</span>
    <span class="k">for</span> <span class="n">plot</span> <span class="ow">in</span> <span class="n">figure</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;\addplot[&quot;</span><span class="p">)[</span><span class="mi">1</span><span class="p">:]:</span>
        <span class="k">if</span> <span class="s2">&quot;coordinates&quot;</span> <span class="ow">not</span> <span class="ow">in</span> <span class="n">plot</span><span class="p">:</span>
            <span class="k">continue</span>
        <span class="n">options</span><span class="p">,</span> <span class="n">rest</span> <span class="o">=</span> <span class="n">plot</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;coordinates&quot;</span><span class="p">,</span> <span class="mi">1</span><span class="p">)</span>
        <span class="n">method</span> <span class="o">=</span> <span class="n">COLOURS</span><span class="p">[</span><span class="n">options</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;,&quot;</span><span class="p">)[</span><span class="mi">0</span><span class="p">]]</span>
        <span class="n">points</span> <span class="o">=</span> <span class="p">[(</span><span class="nb">float</span><span class="p">(</span><span class="n">x</span><span class="p">),</span> <span class="nb">float</span><span class="p">(</span><span class="n">y</span><span class="p">))</span> <span class="k">for</span> <span class="n">x</span><span class="p">,</span> <span class="n">y</span> <span class="ow">in</span> <span class="n">re</span><span class="o">.</span><span class="n">findall</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;\(([-\d.]+),([-\d.]+)\)&quot;</span><span class="p">,</span> <span class="n">rest</span><span class="o">.</span><span class="n">split</span><span class="p">(</span><span class="s2">&quot;};&quot;</span><span class="p">)[</span><span class="mi">0</span><span class="p">])]</span>
        <span class="n">band</span> <span class="o">=</span> <span class="n">re</span><span class="o">.</span><span class="n">search</span><span class="p">(</span><span class="sa">r</span><span class="s2">&quot;name path=\w_[a-z]+(\d+)_([ul])&quot;</span><span class="p">,</span> <span class="n">options</span><span class="p">)</span>
        <span class="k">if</span> <span class="n">band</span><span class="p">:</span>
            <span class="n">key</span> <span class="o">=</span> <span class="p">(</span><span class="n">band</span><span class="p">[</span><span class="mi">1</span><span class="p">],</span> <span class="n">method</span><span class="p">,</span> <span class="p">{</span><span class="s2">&quot;u&quot;</span><span class="p">:</span> <span class="s2">&quot;hi&quot;</span><span class="p">,</span> <span class="s2">&quot;l&quot;</span><span class="p">:</span> <span class="s2">&quot;lo&quot;</span><span class="p">}[</span><span class="n">band</span><span class="p">[</span><span class="mi">2</span><span class="p">]])</span>
        <span class="k">else</span><span class="p">:</span>
            <span class="n">key</span> <span class="o">=</span> <span class="p">(</span><span class="s2">&quot;50&quot;</span> <span class="k">if</span> <span class="s2">&quot;dashed&quot;</span> <span class="ow">in</span> <span class="n">options</span> <span class="k">else</span> <span class="s2">&quot;100&quot;</span><span class="p">,</span> <span class="n">method</span><span class="p">,</span> <span class="s2">&quot;mean&quot;</span><span class="p">)</span>
            <span class="n">shift</span> <span class="o">=</span> <span class="p">{</span><span class="s2">&quot;eegnet&quot;</span><span class="p">:</span> <span class="mi">0</span><span class="p">,</span> <span class="s2">&quot;projavg&quot;</span><span class="p">:</span> <span class="mf">1.5</span><span class="p">,</span> <span class="s2">&quot;rlavg&quot;</span><span class="p">:</span> <span class="o">-</span><span class="mf">1.5</span><span class="p">}[</span><span class="n">method</span><span class="p">]</span>
            <span class="n">points</span> <span class="o">=</span> <span class="p">[(</span><span class="n">x</span> <span class="o">+</span> <span class="n">shift</span><span class="p">,</span> <span class="n">y</span><span class="p">)</span> <span class="k">for</span> <span class="n">x</span><span class="p">,</span> <span class="n">y</span> <span class="ow">in</span> <span class="n">points</span><span class="p">]</span>
        <span class="k">assert</span> <span class="n">key</span> <span class="ow">not</span> <span class="ow">in</span> <span class="n">curves</span><span class="p">,</span> <span class="n">key</span>
        <span class="n">curves</span><span class="p">[</span><span class="n">key</span><span class="p">]</span> <span class="o">=</span> <span class="n">points</span>
    <span class="k">for</span> <span class="n">share</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;100&quot;</span><span class="p">,</span> <span class="s2">&quot;50&quot;</span><span class="p">):</span>
        <span class="n">keys</span> <span class="o">=</span> <span class="p">[(</span><span class="n">share</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">s</span><span class="p">)</span> <span class="k">for</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">COLOURS</span><span class="o">.</span><span class="n">values</span><span class="p">()</span> <span class="k">for</span> <span class="n">s</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;mean&quot;</span><span class="p">,</span> <span class="s2">&quot;lo&quot;</span><span class="p">,</span> <span class="s2">&quot;hi&quot;</span><span class="p">)]</span>
        <span class="n">rounds</span> <span class="o">=</span> <span class="p">[</span><span class="n">x</span> <span class="k">for</span> <span class="n">x</span><span class="p">,</span> <span class="n">_</span> <span class="ow">in</span> <span class="n">curves</span><span class="p">[</span><span class="n">keys</span><span class="p">[</span><span class="mi">0</span><span class="p">]]]</span>
        <span class="k">for</span> <span class="n">k</span> <span class="ow">in</span> <span class="n">keys</span><span class="p">:</span>
            <span class="k">assert</span> <span class="p">[</span><span class="n">x</span> <span class="k">for</span> <span class="n">x</span><span class="p">,</span> <span class="n">_</span> <span class="ow">in</span> <span class="n">curves</span><span class="p">[</span><span class="n">k</span><span class="p">]]</span> <span class="o">==</span> <span class="n">rounds</span><span class="p">,</span> <span class="n">k</span>
        <span class="k">for</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">COLOURS</span><span class="o">.</span><span class="n">values</span><span class="p">():</span>
            <span class="k">for</span> <span class="n">i</span> <span class="ow">in</span> <span class="nb">range</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">rounds</span><span class="p">)):</span>
                <span class="n">lo</span><span class="p">,</span> <span class="n">mid</span><span class="p">,</span> <span class="n">hi</span> <span class="o">=</span> <span class="p">(</span><span class="n">curves</span><span class="p">[(</span><span class="n">share</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">s</span><span class="p">)][</span><span class="n">i</span><span class="p">][</span><span class="mi">1</span><span class="p">]</span> <span class="k">for</span> <span class="n">s</span> <span class="ow">in</span> <span class="p">(</span><span class="s2">&quot;lo&quot;</span><span class="p">,</span> <span class="s2">&quot;mean&quot;</span><span class="p">,</span> <span class="s2">&quot;hi&quot;</span><span class="p">))</span>
                <span class="k">assert</span> <span class="nb">abs</span><span class="p">((</span><span class="n">lo</span> <span class="o">+</span> <span class="n">hi</span><span class="p">)</span> <span class="o">/</span> <span class="mi">2</span> <span class="o">-</span> <span class="n">mid</span><span class="p">)</span> <span class="o">&lt;</span> <span class="mf">.011</span><span class="p">,</span> <span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">share</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">rounds</span><span class="p">[</span><span class="n">i</span><span class="p">],</span> <span class="n">lo</span><span class="p">,</span> <span class="n">mid</span><span class="p">,</span> <span class="n">hi</span><span class="p">)</span>
        <span class="k">with</span> <span class="nb">open</span><span class="p">(</span><span class="n">out</span> <span class="o">/</span> <span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">name</span><span class="si">}</span><span class="s2">_</span><span class="si">{</span><span class="n">share</span><span class="si">}</span><span class="s2">.dat&quot;</span><span class="p">,</span> <span class="s2">&quot;w&quot;</span><span class="p">)</span> <span class="k">as</span> <span class="n">f</span><span class="p">:</span>
            <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="s2">&quot;round &quot;</span> <span class="o">+</span> <span class="s2">&quot; &quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">m</span><span class="si">}</span><span class="s2">_</span><span class="si">{</span><span class="n">s</span><span class="si">}</span><span class="s2">&quot;</span> <span class="k">for</span> <span class="n">_</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="n">s</span> <span class="ow">in</span> <span class="n">keys</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
            <span class="k">for</span> <span class="n">i</span><span class="p">,</span> <span class="n">x</span> <span class="ow">in</span> <span class="nb">enumerate</span><span class="p">(</span><span class="n">rounds</span><span class="p">):</span>
                <span class="n">f</span><span class="o">.</span><span class="n">write</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">x</span><span class="si">:</span><span class="s2">g</span><span class="si">}</span><span class="s2"> &quot;</span> <span class="o">+</span> <span class="s2">&quot; &quot;</span><span class="o">.</span><span class="n">join</span><span class="p">(</span><span class="sa">f</span><span class="s2">&quot;</span><span class="si">{</span><span class="n">curves</span><span class="p">[</span><span class="n">k</span><span class="p">][</span><span class="n">i</span><span class="p">][</span><span class="mi">1</span><span class="p">]</span><span class="si">:</span><span class="s2">.2f</span><span class="si">}</span><span class="s2">&quot;</span> <span class="k">for</span> <span class="n">k</span> <span class="ow">in</span> <span class="n">keys</span><span class="p">)</span> <span class="o">+</span> <span class="s2">&quot;</span><span class="se">\n</span><span class="s2">&quot;</span><span class="p">)</span>
        <span class="nb">print</span><span class="p">(</span><span class="n">name</span><span class="p">,</span> <span class="n">share</span><span class="p">,</span> <span class="nb">len</span><span class="p">(</span><span class="n">rounds</span><span class="p">),</span> <span class="s2">&quot;rounds&quot;</span><span class="p">,</span> <span class="p">{</span><span class="n">m</span><span class="p">:</span> <span class="n">curves</span><span class="p">[(</span><span class="n">share</span><span class="p">,</span> <span class="n">m</span><span class="p">,</span> <span class="s2">&quot;mean&quot;</span><span class="p">)][</span><span class="o">-</span><span class="mi">1</span><span class="p">][</span><span class="mi">1</span><span class="p">]</span> <span class="k">for</span> <span class="n">m</span> <span class="ow">in</span> <span class="n">COLOURS</span><span class="o">.</span><span class="n">values</span><span class="p">()})</span>
</pre></div>

</div>
</details>

## Results

<div class="exp-result-card">
<div class="plotly-wrap" data-src="../../assets/data/spdnet_federated.json" data-title="spdnet_federated"></div>
<details class="exp-params" open>
<summary>commands · spdnet_federated (1)</summary>
<div class="exp-log-text"># commit 4ad137e
uv run python 4-deeplearning/fedspdnet_figures/extract.py &lt;article sources&gt;/convergence_figure.tex</div>
</details>
<details class="exp-log">
<summary>stdout</summary>
<div class="exp-log-text">weibo 100 50 rounds {&#x27;eegnet&#x27;: 39.9, &#x27;projavg&#x27;: 43.31, &#x27;rlavg&#x27;: 43.32}
weibo 50 50 rounds {&#x27;eegnet&#x27;: 36.43, &#x27;projavg&#x27;: 41.16, &#x27;rlavg&#x27;: 41.19}
physionet 100 50 rounds {&#x27;eegnet&#x27;: 38.34, &#x27;projavg&#x27;: 39.47, &#x27;rlavg&#x27;: 39.47}
physionet 50 50 rounds {&#x27;eegnet&#x27;: 38.0, &#x27;projavg&#x27;: 39.48, &#x27;rlavg&#x27;: 39.48}
</div>
</details>
</div>

## Config

`4-deeplearning/experiments/spdnet_federated.yaml`

<a class="back-link" href="../../chapters/4-deeplearning/">← All experiments in 4 · Deep Learning</a>
