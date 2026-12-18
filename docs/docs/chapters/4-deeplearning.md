# Deep learning on the SPD manifold · Volume I, chapter 3

Neural network layers that operate directly on covariance matrices — SPDNet —
and what their building blocks cost: the ReEig threshold, the batch-norm layer,
and the aggregation used when training is split across sites.

The layers come from
[`yetanotherspdnet`](https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet),
so this chapter is plain PyTorch and does not use the backend layer the other
chapters share.

## Data

`spdnet_architecture` and `spdnet_eeg_covariance` download what they need on
first run: the Salinas hyperspectral scene into `data/hyperspectral/`, and one
recording of the
[EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
(PhysioNet) into `data/eeg/`. `spdnet_batchnorm_cost`, `spdnet_reeig_spectrum`,
`spdnet_stiefel_aggregation` and `spdnet_wishart_model` are simulated.

The other pages either read back results computed elsewhere (`spdnet_benchmark`,
`spdnet_federated`, `spdnet_jstars`) or need HDM05 and HyperLeaf, which are not
distributed with this repository. The ground-penetrating radar images behind
`spdnet_jstars` are not public.

## Caveats

**Apple Silicon is not supported.** The scripts refuse `--device mps` rather
than failing obscurely later: Metal has no `float64`, and `torch.linalg.eigh` is
not implemented there — that single operation is behind ReEig, LogEig, `sqrtm`
and every mean used here. Forcing a CPU fallback with
`PYTORCH_ENABLE_MPS_FALLBACK=1` is also pointless: it measured 0.388 s against
0.364 s for running on the CPU directly.

Use `--device cpu` or `--device cuda`.

## Experiments

<!-- experiments-start -->
<div class="exp-chapter">
<div class="exp-group">
<h3 class="exp-group-heading">Deep learning · SPDnet</h3>
<div class="exp-grid">
<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_architecture</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">One covariance of Salinas followed through a small trained SPDnet, and three windows with their predicted probabilities</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">illustration</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/architecture_figure/main.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_architecture/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_batchnorm_cost</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">Time and retained autograd memory of the SPD batch-norm layer, hand-written backward against automatic differentiation</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">batchnorm</span><span class="exp-tag">cost</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/batchnorm_cost/main.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_batchnorm_cost/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_benchmark</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">Batch-norm benchmark E1 of spdnet-benchmark-demo (pinned commit 1aa9e62) read back and drawn for the SPDnet chapter, grouped and leaky HyperLeaf splits</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">batchnorm</span><span class="exp-tag">benchmark</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/benchmark_e1/collect_e1.py &lt;E1 dir&gt; &lt;out dir&gt;</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_benchmark/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_eeg_covariance</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">Covariance of one EEG trial of PhysioNet's motor imagery data set, next to the electrodes it was recorded on</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">eeg</span><span class="exp-tag">illustration</span></div>
<div class="exp-run"><code>uv run --with mne python 4-deeplearning/eeg_covariance/main.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_eeg_covariance/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_federated</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">Test F1 score along the communication rounds in federated learning of SPDnet on EEG (FedSPDnet, EUSIPCO 2026), read back from the article's figures</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">federated</span><span class="exp-tag">eeg</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/fedspdnet_figures/extract.py &lt;convergence_figure.tex&gt; &lt;out dir&gt;</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_federated/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_jstars</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">GPR results of JSTARS25 (RCNet, SRCNet) read back from the article's tikzplotlib exports and redrawn in the dissertation's style</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">covariance-pooling</span><span class="exp-tag">gpr</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/jstars25_figures/extract.py &lt;figures dir&gt; &lt;out dir&gt;</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_jstars/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_real_backward</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">One forward and backward pass of BiMap-BatchNorm-ReEig-LogEig at the sizes of HDM05 and HyperLeaf, hand-written backward against autograd (NaN, out of memory or neither)</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">batchnorm</span><span class="exp-tag">autograd</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/batchnorm_cost/real_backward.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_real_backward/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_reeig_real</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">ReEig threshold against the spectra of HDM05 and HyperLeaf, and the Loewner factor of LogEig it caps</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">reeig</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/reeig_spectrum/real_data.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_reeig_real/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_reeig_spectrum</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">What the ReEig threshold does to the spectrum of a CovPool matrix, and the 1/eps bound it puts on the Loewner factor of the backward pass</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">reeig</span><span class="exp-tag">covariance</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/reeig_spectrum/main.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_reeig_spectrum/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_stiefel_aggregation</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">Order at which the projavg and rlavg aggregations coincide on the Stiefel manifold</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">stiefel</span><span class="exp-tag">federated</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/stiefel_aggregation/main.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_stiefel_aggregation/">Parameters &amp; details →</a>
</div>

<div class="exp-card">
<div class="exp-card-head">
<div class="exp-name">spdnet_wishart_model</div>
<span class="exp-results-badge">Results available</span>
</div>
<div class="exp-desc">Does the batch-norm mean matched to the Wishart model win, and by how much, as the degrees of freedom grow</div>
<div class="exp-tags"><span class="exp-tag">deeplearning</span><span class="exp-tag">spdnet</span><span class="exp-tag">batchnorm</span><span class="exp-tag">wishart</span></div>
<div class="exp-run"><code>uv run python 4-deeplearning/wishart_model/df_sweep.py</code></div>
<a class="exp-details-link" href="../../experiments/spdnet_wishart_model/">Parameters &amp; details →</a>
</div>
</div>
</div>
</div>
<!-- experiments-end -->
