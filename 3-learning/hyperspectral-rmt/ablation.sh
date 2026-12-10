#!/bin/bash
# Single-seed ablation of the gap published in ICML24 on Salinas: start from
# the matched chain and change, one at a time, what differed between the two
# published pipelines (K-means start, empty clusters, stopping, centring of
# each window). Run on ame, 2026-12-10, at commits e947ed5 (A-F) and 313dbaf
# (G-I, --center-windows). Then collect_ablation.py builds the table.
#   bash ablation.sh <out_dir>
set -e
OUT=${1:?out dir}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
run() { m=$1; name=$2; shift 2; mkdir -p $OUT/${m}_$name
  uv run python 3-learning/hyperspectral-rmt/main.py --scene salinas --stride 3 --n_init 5 \
    --n_features 5 --window_size 5 --seed 42 --methods $m --storage-path $OUT/${m}_$name "$@" \
    > $OUT/${m}_$name/log.txt 2>&1; }
run SCM A_ours --init labels --tol 1e-3 --max_iter 30
run SCM B_points --init points --tol 1e-3 --max_iter 30
run SCM C_norevive --init labels --tol 1e-3 --max_iter 30 --no-revive-empty
run SCM D_points_norevive --init points --tol 1e-3 --max_iter 30 --no-revive-empty
run SCM E_pyriemann --init points --tol 1e-6 --max_iter 100 --no-revive-empty
run SCM F_icmlrmt --init labels --tol 1e-3 --max_iter 100 --no-revive-empty
run RMT A_ours --init labels --tol 1e-3 --max_iter 30
run RMT B_points --init points --tol 1e-3 --max_iter 30
run RMT E_pyriemann --init points --tol 1e-6 --max_iter 100 --no-revive-empty
run RMT F_icmlrmt --init labels --tol 1e-3 --max_iter 100 --no-revive-empty
run SCM G_centred --init labels --tol 1e-3 --max_iter 30 --center-windows
run SCM H_centred_pyriemann --init points --tol 1e-6 --max_iter 100 --no-revive-empty --center-windows
run RMT I_centred --init labels --tol 1e-3 --max_iter 30 --center-windows
