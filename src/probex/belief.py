"""Discrete Bayesian belief over the K candidate models.

    P(model k | y) ∝ P(y | model k) · P(model k)

The likelihood comes from the probe (`Probe.loglik`), under the robot's assumed noise model.
Every strategy uses this same update; only the choice of probe differs.
"""
from __future__ import annotations

import numpy as np


def normalize_log(logp: np.ndarray) -> np.ndarray:
    logp = logp - logp.max(axis=-1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    """Entropy in bits along the last axis."""
    q = np.clip(p, 1e-300, 1.0)
    return -np.sum(np.where(p > 0, p * np.log2(q), 0.0), axis=-1)


def initial_belief(cfg: dict, K: int) -> np.ndarray:
    prior = cfg["belief"]["prior"]
    if prior == "uniform":
        return np.full(K, 1.0 / K)
    p = np.asarray(prior, dtype=float)
    assert p.shape == (K,), f"prior must have {K} entries"
    return p / p.sum()


def update(belief: np.ndarray, loglik: np.ndarray) -> np.ndarray:
    """One Bayes update given log P(reading | model k) for each k."""
    return normalize_log(np.log(np.clip(belief, 1e-300, 1)) + loglik)


def simulate_posteriors(belief: np.ndarray, probe, n_samples: int, rng: np.random.Generator):
    """Imagine running `probe`: for each model k, draw n_samples readings as if k were true
    (robot's assumed noise model) and compute the posterior each would produce.

    Returns  weights (K*n,)  probability of each imagined outcome (b_k / n)
             posteriors (K*n, K)
    """
    K = len(belief)
    obs = probe.imagine(n_samples, rng)                        # (K, n, 1)
    post = update(belief, probe.loglik(obs))                   # (K, n, K)
    return np.repeat(belief / n_samples, n_samples), post.reshape(K * n_samples, K)
