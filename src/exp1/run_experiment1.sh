#!/usr/bin/env bash
# 4 methods x 2 label fractions x 3 seeds = 24 runs. Skips runs that already finished.
set -euo pipefail
ROOT=${1:?usage: bash run_experiment1.sh /path/to/HF_Lung_V1}
[ -f cache/summary.json ] || python prepare_data.py --root "$ROOT" --out cache
for seed in 0 1 2; do
  for frac in 0.1 0.2; do
    for m in supervised mean_teacher random_warp phase_warp; do
      tag="${m}_f$([ "$frac" = 0.1 ] && echo 10 || echo 20)_s${seed}"
      [ -f "results/$tag.json" ] || python train.py --method "$m" --frac "$frac" --seed "$seed"
    done
  done
done
python summarize.py | tee results/summary.txt
