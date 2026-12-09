"""Make all summary tables and plots for a results directory.

    python scripts/plot_results.py results/default
    python scripts/plot_results.py results/probe_cost --x task.target_width --facet costs.probe_cost
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probex.analysis import make_all

ap = argparse.ArgumentParser()
ap.add_argument("results_dir")
ap.add_argument("--x", default=None, help="sweep key for the x-axis (default: first sweep key)")
ap.add_argument("--facet", default=None, help="sweep key for panels / heatmap rows")
args = ap.parse_args()
make_all(args.results_dir, args.x, args.facet)
