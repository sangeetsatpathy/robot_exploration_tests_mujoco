#!/usr/bin/env bash
# Reproduce every experiment in the report: tests, physics check, all sweeps, all plots.
# ~12 minutes on 4 cores. Results land in results/<experiment>/ (plots in results/<experiment>/plots/).
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pytest tests -q
python scripts/sanity_check.py
for exp in generalized sensors cost_attention sensor_mismatch mixed_bias; do
  echo "=== $exp ==="
  python scripts/run_experiment.py --config "configs/$exp.yaml"
  python scripts/plot_results.py "results/$exp"
done
echo "Done. See results/*/plots/summary.csv and the figures there."
