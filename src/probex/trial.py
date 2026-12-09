"""One trial = one unknown block, one strategy, from prior to final outcome.

    belief <- prior;  state <- starting values
    repeat up to task.max_probes:
        probe <- strategy.select_probe(belief)          # the only strategy-specific step
        if probe is None: break
        reading from the TRUE block (true noise); Bayes update (robot's assumed noise)
        pay the probe's effort; add its state change (true, and predicted under each model)
    pay state_cost of the accumulated state (undo it) before the task push
    push <- controller.choose(belief)                   # full belief, or θ̂ (controller: map)
    simulate the push on the TRUE block in MuJoCo; success if it stops in the target

Common random numbers: the true parameters and the noise for probe #i and the task push depend
only on (seed, trial, stage), never on the strategy, so strategies face identical blocks and noise.
"""
from __future__ import annotations

import zlib

import numpy as np

from . import belief as B
from .controller import TaskController
from .env import BlockSlideSim
from .models import PredictionTable
from .probes import Probe
from .state import StateModel
from .strategies import Context, Strategy

TASK_STAGE, TRUTH_STAGE = 100, 999_999


def trial_rng(seed: int, trial: int, stage: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(trial), int(stage)])


def sample_true_params(cfg: dict, table: PredictionTable, trial: int) -> tuple[float, float, int]:
    """(mass, mu, k) for this trial. k = index of the grid model (nearest one, if off-grid)."""
    rng = trial_rng(cfg["seed"], trial, TRUTH_STAGE)
    M, mode = table.models, cfg["physics"]["true_params"]
    if mode == "grid":
        k = int(rng.integers(len(M)))
        return float(M.masses[k]), float(M.frictions[k]), k
    if mode == "continuous":
        m = float(rng.uniform(min(cfg["physics"]["masses"]), max(cfg["physics"]["masses"])))
        mu = float(rng.uniform(min(cfg["physics"]["frictions"]), max(cfg["physics"]["frictions"])))
        return m, mu, M.nearest(m, mu)
    raise ValueError(f"physics.true_params must be 'grid' or 'continuous', got {mode}")


def run_trial(cfg: dict, table: PredictionTable, controller: TaskController, probes: list[Probe],
              state: StateModel, sim: BlockSlideSim, strategy: Strategy, trial: int) -> dict:
    seed = int(cfg["seed"])
    K = len(table.models)
    mass, mu, k_true = sample_true_params(cfg, table, trial)

    b = np.eye(K)[k_true] if strategy.oracle else B.initial_belief(cfg, K)
    ctx = Context(cfg, table, controller, probes, state,
                  rng=np.random.default_rng([seed, trial, zlib.crc32(strategy.name.encode())]))
    s_true = state.fresh_true()
    effort = 0.0
    used: list[Probe] = []

    # ---------------- exploration
    for i in range(int(cfg["task"]["max_probes"])):
        a = strategy.select_probe(b, ctx)
        if a is None:
            break
        p = probes[a]
        b = B.update(b, p.loglik(p.observe(mass, mu, trial_rng(seed, trial, i))))
        effort += p.effort
        for v, d in p.delta_true(mass, mu).items():
            s_true[v] += d
        for v, d in p.delta_pred.items():
            ctx.s_pred[v] = ctx.s_pred[v] + d
        ctx.probes_done += 1
        used.append(p)
    state_cost = float(state.cost(s_true)) if used else 0.0

    # ---------------- task push
    a, ev = controller.choose(b, strategy.controller)
    F, T = table.pushes.forces[a], table.pushes.durations[a]
    eps = trial_rng(seed, trial, TASK_STAGE).normal() * float(cfg["physics"]["actuation_noise"])
    x = sim.push(mass, mu, F * (1 + eps), T)
    success = abs(x - controller.target) <= controller.half_w
    cost = effort + state_cost

    return {
        "trial": trial, "strategy": strategy.name, "strategy_type": strategy.type_name,
        "true_mass": mass, "true_mu": mu, "true_k": k_true,
        "n_probes": len(used),
        "probe": used[0].name if used else "none",
        "probe_seq": ";".join(p.name for p in used),
        **{f"state_{v}": val for v, val in s_true.items()},
        "entropy_at_task": float(B.entropy(b)),
        "p_true_at_task": float(b[k_true]),
        "map_correct": bool(np.argmax(b) == k_true),
        "push_force": F, "push_dur": T, "expected_success": ev,
        "final_x": x, "error": x - controller.target, "success": bool(success),
        "effort": effort, "state_cost": state_cost, "cost": cost,
        "utility": float(cfg["costs"]["success_reward"]) * success - cost,
    }
