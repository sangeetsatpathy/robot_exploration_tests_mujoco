"""Abstract state: named variables that probes change, and the cost of undoing that change.

    state:      {height: 0.0, displacement: 0.0}       # your variables and starting values
    state_cost: "0.5*height + 0.5*displacement"         # cost to undo, paid once before the task push

Each probe adds its `state_change` to the variables. A change may depend on the unknown
parameters (e.g. "0.3/m"), so the robot only knows the state *as predicted under each model*;
the true state uses the true parameters. Strategies plan with the expected cost under their belief.
The state does not affect the task push itself.
"""
from __future__ import annotations

import numpy as np


def eval_expr(expr, names: dict) -> np.ndarray:
    """Evaluate a config expression (number or string) with the given variable names (numpy allowed)."""
    if isinstance(expr, (int, float)):
        return np.asarray(float(expr))
    return np.asarray(eval(str(expr), {"__builtins__": {}, "np": np}, names), dtype=float)


class StateModel:
    def __init__(self, cfg: dict):
        self.init = {k: float(v) for k, v in (cfg.get("state") or {}).items()}
        self.cost_expr = cfg.get("state_cost", 0.0)

    def check_vars(self, changes: dict, probe_name: str) -> None:
        unknown = set(changes) - set(self.init)
        if unknown:
            raise KeyError(f"probe '{probe_name}' changes undeclared state variable(s) {sorted(unknown)}; "
                           f"declare them under `state:`")

    def fresh_true(self) -> dict:
        return dict(self.init)

    def fresh_pred(self, K: int) -> dict:
        return {k: np.full(K, v) for k, v in self.init.items()}

    def cost(self, state: dict) -> np.ndarray:
        """Cost of undoing a state (scalars, or arrays over models)."""
        if not self.init:
            return np.asarray(0.0)
        return eval_expr(self.cost_expr, dict(state))

    def expected_extra_cost(self, delta_pred: dict, s_pred: dict, belief: np.ndarray) -> float:
        """Expected increase in the undo cost from a probe with per-model changes `delta_pred`."""
        if not self.init:
            return 0.0
        after = {k: s_pred[k] + delta_pred.get(k, 0.0) for k in self.init}
        inc = np.broadcast_to(self.cost(after) - self.cost(s_pred), belief.shape)
        return float(belief @ inc)
