"""Task controller: turns a belief over models into a task push. Shared by every strategy.

S[a, k] = P(success | push a, model k), precomputed once. It accounts for force noise:
the applied force is F·(1+eps), eps ~ N(0, actuation_noise²), integrated with Gauss–Hermite
quadrature by interpolating each model's predicted distance along the force axis.

Two ways to pick a push from belief b:
  "belief" (default):  a = argmax_a Σ_k b_k S[a, k]   — can choose a hedge that covers several models
  "map"    (θ̂):        k̂ = argmax_k b_k;  a = argmax_a S[a, k̂]   — acts as if the likeliest model were certain
"""
from __future__ import annotations

import numpy as np

from .models import PredictionTable

MODES = ("belief", "map")


class TaskController:
    def __init__(self, table: PredictionTable, cfg: dict, n_quad: int = 9):
        self.table = table
        self.target = float(cfg["task"]["target"])
        self.half_w = 0.5 * float(cfg["task"]["target_width"])
        sig = float(cfg["physics"]["actuation_noise"])
        if sig > 0:
            nodes, w = np.polynomial.hermite_e.hermegauss(n_quad)
            eps, eps_w = sig * nodes, w / w.sum()
        else:
            eps, eps_w = np.zeros(1), np.ones(1)
        self.S = self._success_matrix(eps, eps_w)          # (A, K)
        # Tie-break: among pushes with (near-)equal success, prefer the one landing closest to the
        # target centre. Without this, argmax takes the weakest push that just reaches the target edge.
        self._miss = np.abs(table.final - self.target) / max(self.half_w, 1e-9)   # (A, K), 0 = dead centre
        self._tie = 1e-6
        self.best_for_model = np.argmax(self.S - self._tie * self._miss, axis=0)  # (K,) best push if k were true

    def _success_matrix(self, eps, eps_w) -> np.ndarray:
        p, final = self.table.pushes, self.table.final
        nT, nF = p.grid_shape
        forces = p.forces.reshape(nT, nF)[0]
        K = final.shape[1]
        fin = final.reshape(nT, nF, K)
        S = np.zeros((len(p), K))
        for i in range(nT):
            for k in range(K):
                for e, w in zip(eps, eps_w):
                    d = np.interp(forces * (1 + e), forces, fin[i, :, k])
                    S[i * nF:(i + 1) * nF, k] += w * (np.abs(d - self.target) <= self.half_w)
        return S

    def _choice(self, beliefs: np.ndarray, mode: str) -> np.ndarray:
        """Chosen push index for each belief row (N, K) -> (N,)."""
        if mode == "belief":
            return np.argmax(beliefs @ (self.S - self._tie * self._miss).T, axis=-1)
        if mode == "map":
            return self.best_for_model[np.argmax(beliefs, axis=-1)]
        raise ValueError(f"controller must be one of {MODES}, got '{mode}'")

    def choose(self, belief: np.ndarray, mode: str = "belief") -> tuple[int, float]:
        """Chosen push and its expected success under `belief`."""
        a = int(self._choice(belief[None], mode)[0])
        return a, float(self.S[a] @ belief)

    def value(self, beliefs: np.ndarray, mode: str = "belief") -> np.ndarray:
        """Expected success of the push this controller picks, for each belief row (N, K) -> (N,)."""
        return np.sum(self.S[self._choice(beliefs, mode)] * beliefs, axis=-1)
