"""Run sweeps: for each sweep cell, run every strategy on the same n_trials blocks.

Outputs (in results/<name>/):
  config.yaml        fully resolved config (re-run with --config results/<name>/config.yaml)
  trials.csv         one row per (cell, strategy, trial)
  probe_scores.csv   per cell: every probe scored at the prior on every objective. Answers
                     "which probe does each objective prefer, and is it the useful one?"
                     without trial noise.
  cells.csv          per cell: descriptors (e.g. prior outcome spread, for normalised plots)
"""
from __future__ import annotations

import copy
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import belief as B
from . import strategies as S
from .config import apply_cell, sweep_cells
from .controller import TaskController
from .env import BlockSlideSim
from .models import build_table
from .probes import build_probes
from .state import StateModel
from .trial import run_trial


def probe_score_table(cfg: dict, table, controller, probes, state, n: int, seed: int) -> pd.DataFrame:
    """Score every probe at the prior (same imagined readings for every objective).

    eig_bits        expected drop in model entropy               (info_gain)
    decision_bits   expected drop in decision entropy            (decision_info)
    task_value      E[success] after probing, full-belief controller
    task_value_map  E[success] after probing, θ̂ controller
    exp_cost        effort + expected state cost
    net_gain        reward·(task_value − no-probe value) − exp_cost   (task_aware maximises this)
    """
    K = len(table.models)
    b0 = B.initial_belief(cfg, K)
    R = float(cfg["costs"]["success_reward"])
    ctx = S.Context(cfg, table, controller, probes, state, rng=np.random.default_rng(seed))
    costs = ctx.expected_costs(b0)
    v0, v0_map = (float(controller.value(b0[None], m)[0]) for m in ("belief", "map"))
    Z = S.decision_similarity(controller)
    rows = []
    for a, p in enumerate(probes):
        rng = lambda: np.random.default_rng([seed, a])  # noqa: E731  common random numbers
        val = S.expected_task_value(b0, p, controller, "belief", n, rng())
        rows.append({"probe_idx": a, "probe": p.name, "effort": p.effort, "exp_cost": costs[a],
                     "eig_bits": S.expected_info_gain(b0, p, n, rng()),
                     "decision_bits": S.expected_decision_info(b0, p, Z, n, rng()),
                     "task_value": val, "value_no_probe": v0,
                     "net_gain": R * (val - v0) - costs[a],
                     "task_value_map": S.expected_task_value(b0, p, controller, "map", n, rng()),
                     "value_no_probe_map": v0_map})
    return pd.DataFrame(rows)


def cell_descriptors(cfg: dict, table) -> dict:
    """Prior outcome spread: std over models of where the 'mean-best' push lands. target_width /
    spread is the dimensionless 'how much does model uncertainty matter' number."""
    err = table.final - float(cfg["task"]["target"])
    a_c = int(np.argmin((err**2).mean(axis=1)))
    spread = float(table.final[a_c].std())
    return {"prior_outcome_spread": spread,
            "width_over_spread": float(cfg["task"]["target_width"]) / max(spread, 1e-9)}


def run_cell(args) -> tuple[list[dict], pd.DataFrame, dict]:
    base_cfg, cell, cell_id = args
    cfg = apply_cell(base_cfg, cell)
    sim = BlockSlideSim(cfg["physics"])
    table = build_table(cfg, sim, verbose=False)
    controller = TaskController(table, cfg)
    state = StateModel(cfg)
    probes = build_probes(cfg, table.models, state)
    strategies = [S.make(s, cfg) for s in cfg["experiment"]["strategies"]]

    rows = []
    for t in range(int(cfg["experiment"]["n_trials"])):
        for strat in strategies:
            r = run_trial(cfg, table, controller, probes, state, sim, strat, t)
            r.update({"cell": cell_id, **cell})
            rows.append(r)

    ps = probe_score_table(cfg, table, controller, probes, state,
                           int(cfg["experiment"]["probe_score_samples"]), seed=int(cfg["seed"]) + 7)
    for k, v in cell.items():
        ps[k] = v
    ps["cell"] = cell_id
    return rows, ps, {"cell": cell_id, **cell, **cell_descriptors(cfg, table)}


def run_experiment(cfg: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    cells = sweep_cells(cfg)
    for s in cfg["experiment"]["strategies"]:   # fail fast on a bad strategy spec
        S.make(s, cfg)
    for cell in cells:                          # build (and cache) the prediction tables up front
        build_table(apply_cell(cfg, cell))

    jobs = [(copy.deepcopy(cfg), cell, i) for i, cell in enumerate(cells)]
    n_workers = max(1, int(cfg["experiment"]["n_workers"]))
    t0 = time.time()
    print(f"[run] {len(cells)} cells x {len(cfg['experiment']['strategies'])} strategies x "
          f"{cfg['experiment']['n_trials']} trials, {n_workers} worker(s)")
    results = []
    if n_workers == 1:
        for j in jobs:
            results.append(run_cell(j))
            print(f"  cell {j[2] + 1}/{len(jobs)} done ({time.time() - t0:.0f}s)  {j[1]}")
    else:
        with get_context("spawn").Pool(n_workers) as pool:
            for r in pool.imap(run_cell, jobs):
                results.append(r)
                print(f"  cell {len(results)}/{len(jobs)} done ({time.time() - t0:.0f}s)")

    pd.DataFrame([row for rows, _, _ in results for row in rows]).to_csv(out / "trials.csv", index=False)
    pd.concat([ps for _, ps, _ in results], ignore_index=True).to_csv(out / "probe_scores.csv", index=False)
    pd.DataFrame([d for _, _, d in results]).to_csv(out / "cells.csv", index=False)
    print(f"[run] done in {time.time() - t0:.0f}s -> {out}")
    return out
