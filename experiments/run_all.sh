#!/bin/sh
# Full pipeline. Usage: sh run_all.sh <python> <ravdess_dir> <cremad_dir>
#   cremad_dir must contain AudioWAV/ and VideoDemographics.csv
set -e
PY=${1:-python}; RAVDESS=$2; CREMAD=$3
cd "$(dirname "$0")"

$PY -u -W ignore extract.py ravdess "$RAVDESS"
$PY -u -W ignore extract.py cremad "$CREMAD" --emotion-models w2v2_iemocap_superb
$PY -u -W ignore acoustics.py ravdess
$PY -u -W ignore acoustics.py cremad
$PY -u -W ignore evaluate.py ravdess
$PY -u -W ignore evaluate.py cremad
$PY -u -W ignore nap.py
$PY -u -W ignore bootstrap.py --n 1000 --nap-k 8
$PY -u -W ignore backends.py
$PY -u -W ignore analysis.py
for m in ecapa xvector wavlm; do $PY -u -W ignore quality_calibration.py --model $m --n 1000; done
# Slowest step last: the RAVDESS-fine-tuned emotion model on CREMA-D (cross-corpus check)
$PY -u -W ignore extract.py cremad "$CREMAD" --emotion-models w2v2_ravdess_ft
$PY -u -W ignore evaluate.py cremad
echo PIPELINE_DONE
