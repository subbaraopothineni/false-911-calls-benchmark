#!/bin/sh
# Reproduce every number and figure in the paper.
# About 1 hour on 4 CPU cores and 16 GB RAM; needs about 45 GB of free disk while downloading.
# Set BENCH_DATA, BENCH_WORK and BENCH_FIG to choose where data, intermediate results and figures go.
set -e
cd "$(dirname "$0")"
export BENCH_DATA=${BENCH_DATA:-$HOME/bench_data}
export BENCH_WORK=${BENCH_WORK:-$HOME/bench_work}
export BENCH_FIG=${BENCH_FIG:-$HOME/bench_figures}
mkdir -p "$BENCH_DATA/bigideas" "$BENCH_DATA/rr" "$BENCH_WORK" "$BENCH_FIG"
python3 fetch_bigideas.py "$BENCH_DATA/bigideas" $(seq -f %03g 1 16)
KINDS=TEMP,EDA TAG=done_te python3 fetch_bigideas.py "$BENCH_DATA/bigideas" $(seq -f %03g 1 16)
python3 fetch_rr.py
python3 prepare.py
python3 sweep.py
python3 evaluate.py
python3 armb.py
python3 figures.py
