# Clustering a hyperspectral scene

Serves the segmentation-map figure — the one that judges the correction
**downstream** rather than on itself.

## Why this experiment and not the MSE alone

The MSE figure measures an *internal* criterion: the distance between the
estimated mean and the true one. But the claim being made is that the criterion
has left the model, so the estimator has to be judged on the task, and a
segmentation map shows that at a glance.

## The pipeline

```
scene → remove the global mean → PCA to n_features bands
      → sliding window → one covariance per pixel
      → Riemannian K-means → comparison against the ground truth
```

This is where the dimensional regime becomes concrete: a 5×5 window on 5
principal components gives **25 samples for 5 variables**, so $c = 0.2$. Many
matrices, each of them poorly estimated — exactly the regime of the second
panel of the MSE figure.

## What separates the four methods

One thing only: the distance the centroids minimise. The alternation loop, the
restarts and the choice of the best one by inertia are shared and written once.
A comparison therefore measures the correction, not the optimiser.

This differs from the published protocol, where the baselines went through a
different optimiser than the corrected method. The baselines here are markedly
better than the published ones and the gap in favour of the correction is
narrower — but it is a gap in the only thing that ought to vary.

## Running it

```sh
uv run qanat experiment run learning_hyperspectral --scene indianpines --n_init 10
uv run qanat experiment run learning_hyperspectral --scene salinas --stride 2 --n_init 5
```

Indian Pines (145×145) takes about an hour at `stride 1`. Salinas (512×217) is
twenty times larger: `--stride 2` brings it back to a comparable cost, at the
price of map resolution — which the caption has to say.

## Data

`download_scene` fetches the `.mat` files on first run and checks that what
came back really is one: some mirrors answer 200 with a challenge page, and the
error would otherwise only surface three steps later. If the download fails,
put the files in `data/hyperspectral` by hand.

## Constraints

float64, so no `torch-mps` — see `hdrlib.core.xp.require_double`. No
scikit-learn either: it is numpy-only, and the pipeline has to be able to run
on a GPU backend.

## Validation protocol for the published gap (fixed 2026-12-10, before the runs)

The published table (ICML 2024) puts the corrected K-means 23 points of
accuracy above the SCM one on Salinas. Our matched reproduction finds about
1.5. A single-seed ablation on Salinas (seed 42) located the cause: the
baselines went through pyriemann's `Covariances('scm')` / `('lwf')`, which
**centre each window on its own mean**, while the corrected method used the
uncentred `X^T X / n`. Centring alone took SCM from 0.720 to 0.514 (published
0.542); the K-means machinery (initialisation, empty clusters, stopping) moved
it by 4 points at most. This protocol turns that observation into a test.

**Scenes.** Salinas and Indian Pines, the two scenes of the published table
that this package reads, at the published setting $d = 5$, $5 \times 5$ window
($c = 0.2$). Salinas at stride 3 with 5 restarts (as runs 71–73), Indian Pines
at stride 1 with 10 restarts (as published).

**Seeds.** 42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021. The seed
fixes the initial partitions, so all conditions of one seed are paired.

**Conditions**, one qanat run each per scene:

| run | methods | windows | K-means protocol | role |
|---|---|---|---|---|
| P-raw | SCM LW LW-NL RMT | uncentred | ours (random labels, revive, tol 1e-3, 30 it.) | matched comparison |
| P-centred | SCM LW LW-NL RMT | centred (RMT told n − 1 dof) | ours | same, other convention |
| R-base | SCM LW | centred | pyriemann (random pixels, drop empty, tol 1e-6, 100 it.) | published baselines |
| R-rmt | RMT | uncentred | published `KMeans_RMT` (random labels, drop empty, tol 1e-3, 100 it.) | published method |

**Hypotheses and how each is decided** (accuracy primary, mIoU secondary;
mean ± std over seeds, paired differences per seed, two-sided Wilcoxon
signed-rank on the 10 pairs):

1. *Reproduction.* R-rmt minus R-base reproduces the published gap: its mean is
   within two seed standard deviations of the published difference.
2. *Cause.* For every method, P-centred is below P-raw on Salinas, paired over
   seeds; the size of the drop on Indian Pines is reported, not presumed.
3. *Correction on equal footing.* In P-raw and in P-centred, RMT minus the best
   other method, with its spread and test. The claim "the correction helps
   downstream" stands only if this difference is positive and significant.
4. *Optimiser.* R-rmt versus P-raw RMT measures what the published K-means
   protocol is worth on its own.

Nothing is dropped or rerun after the fact; a failed run is reported as such.
