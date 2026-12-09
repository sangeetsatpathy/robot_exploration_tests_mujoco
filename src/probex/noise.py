"""Noise distributions for sensor readings.

All distributions are parameterised by their standard deviation `scale` (plus an optional
constant `bias`), so "noise 0.05" means the same spread whichever shape you choose:

  gaussian   N(0, 1)                        light tails
  laplace    Laplace(0, 1/√2)               sharper peak, heavier tails
  student_t  t_df · sqrt((df−2)/df)         heavy tails (occasional big outliers); df > 2
  uniform    U(−√3, √3)                     bounded; no outliers at all

A reading is  y = true_value + bias + scale · z,  with z drawn from the standardised shape.
The same class gives the robot's likelihood (its *assumed* model) via `logpdf`.
"""
from __future__ import annotations

import math

import numpy as np

_SQRT3 = math.sqrt(3.0)
_LOG_2PI = math.log(2 * math.pi)


class NoiseModel:
    DISTS = ("gaussian", "laplace", "student_t", "uniform")

    def __init__(self, dist: str = "gaussian", bias=0.0, df: float = 4.0):
        if dist not in self.DISTS:
            raise ValueError(f"noise dist must be one of {self.DISTS}, got '{dist}'")
        if dist == "student_t" and df <= 2:
            raise ValueError("student_t needs df > 2 for a finite std")
        self.dist, self.bias, self.df = dist, np.asarray(bias, dtype=float), float(df)

    # ---- standardised (zero mean, unit variance) shape
    def _z(self, rng: np.random.Generator, size) -> np.ndarray:
        if self.dist == "gaussian":
            return rng.normal(size=size)
        if self.dist == "laplace":
            return rng.laplace(0.0, 1 / math.sqrt(2), size=size)
        if self.dist == "student_t":
            return rng.standard_t(self.df, size=size) * math.sqrt((self.df - 2) / self.df)
        return rng.uniform(-_SQRT3, _SQRT3, size=size)

    def _logpdf_z(self, z: np.ndarray) -> np.ndarray:
        if self.dist == "gaussian":
            return -0.5 * z**2 - 0.5 * _LOG_2PI
        if self.dist == "laplace":
            b = 1 / math.sqrt(2)
            return -np.abs(z) / b - math.log(2 * b)
        if self.dist == "student_t":
            df, s = self.df, math.sqrt((self.df - 2) / self.df)
            x = z / s
            c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi) - math.log(s)
            return c - (df + 1) / 2 * np.log1p(x**2 / df)
        # uniform: flat inside; a steep quadratic penalty outside instead of −inf, so one
        # out-of-range reading cannot zero out every model and break the update.
        out = np.maximum(np.abs(z) - _SQRT3, 0.0)
        return -math.log(2 * _SQRT3) - 0.5 * (out / 0.05) ** 2

    # ---- public API
    def sample(self, scale, rng: np.random.Generator, size=None) -> np.ndarray:
        """bias + scale · z. `scale` broadcasts against `size`."""
        scale = np.asarray(scale, dtype=float)
        size = size if size is not None else np.broadcast(scale, self.bias).shape
        return self.bias + scale * self._z(rng, size)

    def logpdf(self, resid: np.ndarray, scale) -> np.ndarray:
        """Elementwise log density of residual = reading − predicted value."""
        scale = np.asarray(scale, dtype=float)
        return self._logpdf_z((resid - self.bias) / scale) - np.log(scale)
