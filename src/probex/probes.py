"""Probes: actions the robot can take before the task push to learn about the block.

Each probe is defined in the config by formulas in m, mu, g:

    - name: lift
      measures: "15/m - g"                    # what it reads
      noise: {std: 0.5, dist: gaussian, bias: 0.0, df: 4.0}   # or just a number (the std)
      assumed: {bias: 0.0}                    # the robot's noise model (defaults to the true one)
      state_change: {height: "0.02*(15/m - g)"}   # added to the state; may depend on m, mu
      effort: 0.03                            # fixed cost

TRUE vs ASSUMED noise: real readings are generated with the true noise model; the robot's
likelihood (and its imagined readings when planning) use the assumed one. They are equal
unless `assumed` overrides something, which tests a wrong sensor model.
"""
from __future__ import annotations

import numpy as np

from .models import ModelSet
from .noise import NoiseModel
from .state import StateModel, eval_expr

_NOISE_KEYS = ("std", "dist", "bias", "df")


def _noise_fields(d: dict) -> dict:
    """Noise settings in `d`: `noise: <std>` or `noise: {std, dist, bias, df}`, or those keys
    directly on `d` (handy for sweeps, e.g. probes.0.bias). Only keys that are present."""
    out = {}
    n = d.get("noise")
    if isinstance(n, dict):
        out.update(n)
    elif n is not None:
        out["std"] = float(n)
    out.update({k: d[k] for k in _NOISE_KEYS if k in d})
    unknown = set(out) - set(_NOISE_KEYS)
    if unknown:
        raise KeyError(f"unknown noise setting(s) {sorted(unknown)}; use {_NOISE_KEYS}")
    return out


class Probe:
    def __init__(self, spec: dict, models: ModelSet, cfg: dict, state: StateModel):
        self.name = spec["name"]
        self.expr = str(spec["measures"])
        self.g = float(cfg["physics"]["gravity"])
        self.effort = float(spec.get("effort", 0.0))
        scale = float(cfg["sensing"]["noise_scale"])
        base = {"std": 0.0, "dist": "gaussian", "bias": 0.0, "df": 4.0}
        tn = {**base, **_noise_fields(spec)}
        an = {**tn, **_noise_fields(spec.get("assumed") or {})}
        if float(tn["std"]) <= 0 or float(an["std"]) <= 0:
            raise ValueError(f"probe '{self.name}' needs a noise std > 0")
        self.std, self.a_std = float(tn["std"]) * scale, float(an["std"]) * scale
        self.true = NoiseModel(tn["dist"], tn["bias"], tn["df"])
        self.assumed = NoiseModel(an["dist"], an["bias"], an["df"])

        self.changes = dict(spec.get("state_change") or {})
        state.check_vars(self.changes, self.name)
        K = len(models)
        self.pred = self.reading(models.masses, models.frictions).reshape(K, 1)       # (K, 1)
        n = self._names(models.masses, models.frictions)
        self.delta_pred = {v: np.broadcast_to(eval_expr(e, n), (K,)).astype(float) for v, e in self.changes.items()}

    def _names(self, m, mu) -> dict:
        return {"m": np.asarray(m, float), "mu": np.asarray(mu, float), "g": self.g}

    def reading(self, m, mu) -> np.ndarray:
        """Noise-free reading for given parameters."""
        return np.broadcast_to(eval_expr(self.expr, self._names(m, mu)), np.shape(m)).astype(float)

    # ---- used by the Bayes update and the strategies (robot's ASSUMED noise model)
    def loglik(self, obs: np.ndarray) -> np.ndarray:
        """log p(reading | model k) for obs of shape (..., 1) -> (..., K)."""
        return self.assumed.logpdf(obs[..., None, :] - self.pred, self.a_std).sum(axis=-1)

    def imagine(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """(K, n, 1) readings the robot expects if each model were true."""
        K = len(self.pred)
        return self.pred[:, None, :] + self.assumed.sample(self.a_std, rng, size=(K, n, 1))

    # ---- used by the trial (TRUE block, TRUE noise model)
    def observe(self, mass: float, mu: float, rng: np.random.Generator) -> np.ndarray:
        h = self.reading(mass, mu).reshape(1)
        return h + self.true.sample(self.std, rng, size=(1,))

    def delta_true(self, mass: float, mu: float) -> dict:
        n = self._names(mass, mu)
        return {v: float(eval_expr(e, n)) for v, e in self.changes.items()}


def build_probes(cfg: dict, models: ModelSet, state: StateModel | None = None) -> list[Probe]:
    state = state or StateModel(cfg)
    probes = [Probe(s, models, cfg, state) for s in cfg.get("probes") or []]
    if not probes:
        raise ValueError("No probes: add entries under `probes:`")
    names = [p.name for p in probes]
    if len(set(names)) != len(names):
        raise ValueError(f"probe names must be unique: {names}")
    return probes
