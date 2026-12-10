#!/bin/bash
# Online Kronecker detector started from the fixed point of the first date
# (init-mode mm, default) or from the identity (as in the code released with
# SP24), everything else equal: Armijo step from alpha_0/t, alpha_0 = 1.
# Then the comparison table of the dissertation (compare_maps.py).
#   bash start_point.sh <out_dir> [backend]     e.g. torch-mps, torch-cuda
# Offline references: rep1/rep5 maps of run_20261209 for the 200x200 zone,
# offline_kronecker.py on scenes 1 and 2 (run below if missing).
set -e
OUT=${1:?out dir}; BE=${2:-torch-mps}
P=2-detection/sar_experiments/compute_detection_real_data
D=2-detection/data/SAR
COM="--wavelet --window-size 7 --backend $BE --quiet"
for job in "scene4_uav200 1" "scene1 1" "scene2 1" "scene4_uav200 5"; do
  set -- $job
  for init in mm identity; do
    uv run $P/online_kronecker.py --data-path $D/$1.npy --repeat-times $2 $COM \
      --init-mode $init --export-path $OUT/$1/rep$2/$init
  done
done
for sc in 1 2; do
  [ -d $OUT/reference/scene${sc}_offline ] || uv run $P/offline_kronecker.py \
    --data-path $D/scene$sc.npy --repeat-times 1 $COM --export-path $OUT/reference/scene${sc}_offline
done
