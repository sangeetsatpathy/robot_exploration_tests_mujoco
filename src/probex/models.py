"""Candidate models, the task-push grid, and the precomputed prediction table.

A candidate model is one full hypothesis about the block: a (mass, friction) pair.
For every (task push, model) we simulate once in MuJoCo and store where the block stops.
The table depends only on physics and the push grid, so it is cached on disk and reused
across sweep cells (changing noise, targets, probes or costs does not re-simulate).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import expand_values, stable_hash
from .env import BlockSlideSim


@dataclass
class ModelSet:
    masses: np.ndarray     # (K,)
    frictions: np.ndarray  # (K,)

    @classmethod
    def from_physics(cls, physics: dict) -> "ModelSet":
        M, MU = np.meshgrid(physics["masses"], physics["frictions"], indexing="ij")
        return cls(M.ravel().astype(float), MU.ravel().astype(float))

    def __len__(self) -> int:
        return len(self.masses)

    def label(self, k: int) -> str:
        return f"m={self.masses[k]:g},mu={self.frictions[k]:g}"

    def nearest(self, mass: float, mu: float) -> int:
        """Nearest grid model in normalised (mass, mu) space (used by the oracle off-grid)."""
        sm = np.ptp(self.masses) or 1.0
        su = np.ptp(self.frictions) or 1.0
        return int(np.argmin(((self.masses - mass) / sm) ** 2 + ((self.frictions - mu) / su) ** 2))


@dataclass
class PushSet:
    forces: np.ndarray       # (A,)
    durations: np.ndarray    # (A,)
    grid_shape: tuple[int, int]  # (n_durations, n_forces); duration-major, forces ascending

    @classmethod
    def from_task(cls, task: dict) -> "PushSet":
        f = np.sort(expand_values(task["push_forces"]))      # sorted: controller interpolates along force
        T = np.sort(expand_values(task["push_durations"]))
        TT, FF = np.meshgrid(T, f, indexing="ij")
        return cls(FF.ravel(), TT.ravel(), (len(T), len(f)))

    def __len__(self) -> int:
        return len(self.forces)


@dataclass
class PredictionTable:
    models: ModelSet
    pushes: PushSet
    final: np.ndarray        # (A, K) where push a leaves the block under model k


def build_table(cfg: dict, sim: BlockSlideSim | None = None, verbose: bool = True) -> PredictionTable:
    key_src = {"physics": {k: v for k, v in cfg["physics"].items() if k not in ("true_params", "actuation_noise")},
               "push_forces": cfg["task"]["push_forces"], "push_durations": cfg["task"]["push_durations"]}
    cache = Path(cfg["experiment"]["cache_dir"]) / f"table_{stable_hash(key_src)}.npz"
    models = ModelSet.from_physics(cfg["physics"])
    pushes = PushSet.from_task(cfg["task"])
    if cache.exists():
        return PredictionTable(models, pushes, np.load(cache)["final"])
    sim = sim or BlockSlideSim(cfg["physics"])
    if verbose:
        print(f"[table] simulating {len(pushes)} task pushes x {len(models)} models ...")
    final = np.array([[sim.push(models.masses[k], models.frictions[k], pushes.forces[a], pushes.durations[a])
                       for k in range(len(models))] for a in range(len(pushes))])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, final=final)
    if verbose:
        print(f"[table] cached -> {cache}")
    return PredictionTable(models, pushes, final)
