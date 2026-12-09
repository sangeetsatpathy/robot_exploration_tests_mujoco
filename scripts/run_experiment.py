"""Run a sweep and save CSVs.

    python scripts/run_experiment.py --config configs/default.yaml
    python scripts/run_experiment.py --config configs/default.yaml --set experiment.n_trials=50 sensing.noise_scale=4
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probex.config import load_config
from probex.experiment import run_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides: key=value (value parsed as YAML)")
    ap.add_argument("--out", default=None, help="output dir (default results/<experiment.name>)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    run_experiment(cfg, args.out or Path("results") / cfg["experiment"]["name"])


if __name__ == "__main__":  # required: worker processes re-import this file
    main()
