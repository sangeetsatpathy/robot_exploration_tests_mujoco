"""Configuration: nested dict loaded from YAML, with defaults, dotted overrides and sweeps.

Everything an experiment depends on lives in one config dict, so a run can be reproduced
from its saved `config.yaml` alone. Read with `get(cfg, "a.b.c")`, write with `set_`.
Integer parts index lists: "probes.3.noise.std".
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "physics": {
        # Candidate models = every (mass, friction) pair.
        "masses": [0.8, 1.0, 1.25],        # kg
        "frictions": [0.2, 0.25, 0.3],     # Coulomb coefficient
        "gravity": 9.81,
        "timestep": 0.002,                 # MuJoCo step (s)
        "horizon": 4.0,                    # simulated time per task push (s)
        "block_half_size": 0.05,           # m
        # How each trial's TRUE parameters are drawn:
        #   grid       -> uniformly from the candidate grid (truth is one of the hypotheses)
        #   continuous -> uniformly within [min, max] of each list (truth usually off-grid)
        "true_params": "grid",
        # Relative std of the task push's force: F_actual = F·(1 + eps). Makes success uncertain.
        "actuation_noise": 0.01,
    },
    "task": {
        "target": 1.0,           # target centre (m); block starts at x = 0
        "target_width": 0.2,     # full width of the success region (m)
        "max_probes": 1,         # probes allowed before the task push (chosen one at a time)
        # Task push grid: lists, or {linspace: [lo, hi, n]} / {logspace: [lo, hi, n]}.
        "push_forces": {"logspace": [0.5, 100.0, 80]},
        "push_durations": [0.05, 0.1, 0.2],
    },
    # Probes: formulas in m, mu, g. Each entry:
    #   name:          label
    #   measures:      expression the probe reads (e.g. "m", "15/m - g")
    #   noise:         std, or {std, dist, bias, df}   dist: gaussian | laplace | student_t | uniform
    #   assumed:       the robot's noise model; any noise key (defaults to the true one)
    #   state_change:  {variable: amount}  number or expression in m, mu, g; added to the state
    #   effort:        fixed cost of running it
    # All probe noise stds are multiplied by sensing.noise_scale.
    "probes": [
        # 15 N upward for 0.2 s: reads vertical acceleration -> mass. Lifts light blocks higher.
        {"name": "lift", "measures": "15/m - g", "noise": {"std": 0.5},
         "state_change": {"height": "0.02*(15/m - g)"}, "effort": 0.03},
        # tilt the surface to 20°: reads sliding acceleration -> friction. Slippery blocks slide further.
        {"name": "tilt", "measures": "g*(0.342 - 0.940*mu)", "noise": {"std": 0.15},
         "state_change": {"displacement": "0.125*g*(0.342 - 0.940*mu)"}, "effort": 0.04},
        # slow constant-speed pull: reads the pulling force mu·m·g. Moves the block 5 cm.
        {"name": "drag", "measures": "mu*m*g", "noise": {"std": 0.2},
         "state_change": {"displacement": 0.05}, "effort": 0.02},
        # 1 N·s impulse: reads slide distance 1/(2 g m² mu) -> m²mu, what the task depends on.
        {"name": "nudge", "measures": "1.0/(2*g*m**2*mu)", "noise": {"std": 0.03},
         "state_change": {"displacement": "1.0/(2*g*m**2*mu)"}, "effort": 0.02},
    ],
    # Abstract state: your variables and their starting values. Probes add to them.
    "state": {"height": 0.0, "displacement": 0.0},
    # Cost of undoing the state change before the task push (expression in the state variables).
    "state_cost": "0.5*height + 0.5*displacement",
    "sensing": {
        "noise_scale": 1.0,      # multiplies every probe's noise std (true and assumed)
    },
    "costs": {
        "success_reward": 1.0,
    },
    "belief": {
        "prior": "uniform",      # or a list of K weights
    },
    "experiment": {
        "name": "default",
        # Each entry: a strategy type name, or {name, type, <settings>} for a variant, e.g.
        #   {name: info_gain_costly, type: info_gain, cost_weight: 2.0}
        #   {name: task_aware_map, type: task_aware, controller: map}
        # Settings: n_samples (all imagined-reading strategies), cost_weight (info_gain,
        # decision_info), allow_skip (task_aware), controller: belief | map (all).
        "strategies": ["direct", "random_probe", "info_gain", "decision_info", "task_aware", "oracle"],
        "n_trials": 300,
        "sweep": {},             # e.g. {task.target_width: [0.1, 0.4], sensing.noise_scale: [1, 2]}
        "n_workers": 1,
        "probe_score_samples": 256,   # imagined readings per model for the probe-score table
        "cache_dir": ".cache",
    },
}


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)     # lists (e.g. probes) are replaced, not merged
    return out


def _step(cur: Any, part: str) -> tuple[bool, Any]:
    if isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
        return True, cur[int(part)]
    if isinstance(cur, dict) and part in cur:
        return True, cur[part]
    return False, None


def get(cfg: dict, key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        ok, cur = _step(cur, part)
        if not ok:
            return default
    return cur


# Sections whose keys are free-form (no typo check)
_FREE = ("state", "probes")


def set_(cfg: dict, key: str, value: Any) -> None:
    """Dotted assignment. Rejects keys not in DEFAULTS (catches typos), except inside free-form
    sections (state variables, probe entries)."""
    parts = key.split(".")
    cur: Any = cfg
    for p in parts[:-1]:
        cur = cur[int(p)] if isinstance(cur, list) else cur.setdefault(p, {})
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
        return
    if parts[0] not in _FREE and last not in cur:
        parent = get(DEFAULTS, ".".join(parts[:-1])) if len(parts) > 1 else DEFAULTS
        if not isinstance(parent, dict) or last not in parent:
            raise KeyError(f"Unknown config key '{key}' (typo?)")
    cur[last] = value


def parse_override(s: str) -> tuple[str, Any]:
    """'task.target_width=0.1' -> ('task.target_width', 0.1). Values parsed as YAML."""
    key, _, raw = s.partition("=")
    return key.strip(), yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    for o in overrides or []:
        k, v = parse_override(o)
        set_(cfg, k, v)
    return cfg


def expand_values(spec: Any) -> np.ndarray:
    """Turn a list / linspace / logspace spec into a 1-D array."""
    if isinstance(spec, dict):
        if "linspace" in spec:
            lo, hi, n = spec["linspace"]
            return np.linspace(lo, hi, int(n))
        if "logspace" in spec:
            lo, hi, n = spec["logspace"]
            return np.geomspace(lo, hi, int(n))
        raise ValueError(f"Bad value spec {spec}")
    return np.asarray(spec, dtype=float)


def sweep_cells(cfg: dict) -> list[dict]:
    """Cartesian product of experiment.sweep -> list of {dotted_key: value}."""
    sweep = get(cfg, "experiment.sweep") or {}
    if not sweep:
        return [{}]
    keys = list(sweep)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[sweep[k] for k in keys])]


def apply_cell(cfg: dict, cell: dict) -> dict:
    out = copy.deepcopy(cfg)
    for k, v in cell.items():
        set_(out, k, v)
    return out


def stable_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]
