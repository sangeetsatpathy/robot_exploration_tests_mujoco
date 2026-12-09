"""Walk through single trials step by step (useful for understanding / debugging).

    python scripts/demo_trial.py --trial 3
    python scripts/demo_trial.py --config configs/sensors.yaml --trial 0
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probex import strategies as S
from probex.config import load_config
from probex.controller import TaskController
from probex.env import BlockSlideSim
from probex.models import build_table
from probex.probes import build_probes
from probex.state import StateModel
from probex.trial import run_trial

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--trial", type=int, default=0)
ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. task.target_width=0.1")
args = ap.parse_args()

cfg = load_config(args.config, args.set)
sim = BlockSlideSim(cfg["physics"])
table = build_table(cfg, sim)
ctrl = TaskController(table, cfg)
state = StateModel(cfg)
probes = build_probes(cfg, table.models, state)
print("candidate models:", [table.models.label(k) for k in range(len(table.models))])
print("probes:", ", ".join(f"{p.name} (effort {p.effort:g})" for p in probes))
for spec in cfg["experiment"]["strategies"]:
    r = run_trial(cfg, table, ctrl, probes, state, sim, S.make(spec, cfg), args.trial)
    print(f"{r['strategy']:>15} | true m={r['true_mass']:.3g} mu={r['true_mu']:.3g} | probe {r['probe']:<6} | "
          f"P(true)={r['p_true_at_task']:.2f} H={r['entropy_at_task']:.2f}b | "
          f"push F={r['push_force']:.3g}N T={r['push_dur']:.3g}s E[succ]={r['expected_success']:.2f} | "
          f"x={r['final_x']:.3f} success={r['success']} cost={r['cost']:.3f} utility={r['utility']:.2f}")
