#!/usr/bin/env bash
# Cartes de détection sur la série UAVSAR SDelta_28518_02 (segment 1), telles
# que tracées au chapitre détection du mémoire (run du 2026-12-09, torch-cuda).
#
#  A. scène entière 500x800, 68 dates, p=3 : trvg gaussien et robuste hors ligne ;
#  B. zone 200x200 (lignes 150-350, colonnes 300-500), ondelettes (p=12),
#     série rejouée en palindrome x1, x5, x10 (T = 68, 340, 680) : robuste et
#     Kronecker, hors ligne et en ligne.
#
# L'estimée sous H1 du robuste en ligne est menée à 30 itérations : à 5, elle
# reste loin du maximum de vraisemblance en dimension 12 et la statistique
# devient négative.
#
# Avec --dates 2,4, seule la zone est traitée, sur les 2 puis les 4 premières
# dates de la série (sorties dans datesN/).
#
# Usage : bash uavsar_maps.sh [--storage_path DIR] [--backend torch-cuda] [--dates 2,4]
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${SCRIPT_DIR}/../../data/SAR"
OUT="${SCRIPT_DIR}/uavsar_results"
BACKEND="torch-cuda"
DATES=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --storage_path|--storage-path) OUT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --dates) DATES="$2"; shift 2 ;;
    *) shift ;;
  esac
done
COM=(--window-size 7 --backend "$BACKEND" --quiet)

# Zone 200x200, au format attendu par load_sits (fichier + variante time_first)
if [[ ! -f "$DATA_DIR/scene4_uav200_time_first.npy" ]]; then
  uv run python - "$DATA_DIR" <<'PY'
import sys, numpy as np
d = sys.argv[1] + "/"
a = np.load(d + "Scene4_cropped.npy", mmap_mode="r")
c = np.ascontiguousarray(a[150:350, 300:500])
np.save(d + "scene4_uav200.npy", c)
np.save(d + "scene4_uav200_time_first.npy", np.ascontiguousarray(c.transpose(3, 0, 1, 2)))
PY
fi

# Les quatre détecteurs sur la zone : zone <sous-dossier> <options de dates>
zone() {
  local sub="$1"; shift
  local D=(--data-path "$DATA_DIR/scene4_uav200.npy" --wavelet "$@" "${COM[@]}" --export-path "$OUT/$sub")
  uv run "$SCRIPT_DIR/offline_dcg.py" "${D[@]}"
  uv run "$SCRIPT_DIR/offline_kronecker.py" "${D[@]}"
  uv run "$SCRIPT_DIR/online_dcg.py" "${D[@]}" --iter-max 30
  uv run "$SCRIPT_DIR/online_kronecker.py" "${D[@]}"
}

if [[ -n "$DATES" ]]; then
  for n in ${DATES//,/ }; do zone "dates$n" --n-dates "$n"; done
  exit 0
fi

# A. scène entière
for det in gaussian dcg; do
  uv run "$SCRIPT_DIR/offline_$det.py" --data-path "$DATA_DIR/Scene4_cropped.npy" "${COM[@]}" \
    --export-path "$OUT/full"
done

# B. zone 200x200, hors ligne / en ligne
for rep in 1 5 10; do
  zone "rep$rep" --repeat-times "$rep"
done
