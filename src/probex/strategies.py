"""Exploration strategies: the only thing that differs between methods.

Before each probe opportunity a strategy answers: "Given my current belief, which probe should
I run (or None to stop)?" Readings, the Bayes update, the task controller and costs are shared.

  direct         never probes; pushes on the prior (a hedge)
  random_probe   a uniformly random probe
  info_gain      benefit = expected drop in entropy over the models (bits)
  decision_info  benefit = expected drop in entropy over *decisions*: models whose best pushes
                 are interchangeable count as one (bits)
  task_aware     benefit = reward · (E[success after probe] − E[success now])

All three pick argmax of  benefit − cost_weight · expected cost, and with allow_skip they don't
probe when that is ≤ 0. Defaults: info_gain / decision_info ignore cost (cost_weight 0, always
probe); task_aware counts it (cost_weight 1, allow_skip). Change either with a named variant.
  oracle         told the true model; never probes (upper bound)

In `experiment.strategies`, an entry is a type name or a named variant with settings:
    {name: info_gain_costly, type: info_gain, cost_weight: 5.0, allow_skip: true}
    {name: task_aware_nocost, type: task_aware, cost_weight: 0, allow_skip: false}
    {name: task_aware_map,  type: task_aware, controller: map}
Add a new type by subclassing `Strategy` and decorating it with `@register("type_name")`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .belief import entropy, simulate_posteriors
from .controller import TaskController
from .models import PredictionTable
from .probes import Probe
from .state import StateModel


@dataclass
class Context:
    """What a strategy is allowed to see. (Never the true parameters.)"""
    cfg: dict
    table: PredictionTable
    controller: TaskController
    probes: list[Probe]
    state: StateModel
    rng: np.random.Generator
    s_pred: dict = None           # {var: (K,)} state predicted under each model
    probes_done: int = 0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.s_pred is None:
            self.s_pred = self.state.fresh_pred(len(self.table.models))

    def expected_costs(self, belief: np.ndarray) -> np.ndarray:
        """Effort + expected extra state cost of each probe, under the current belief."""
        return np.array([p.effort + self.state.expected_extra_cost(p.delta_pred, self.s_pred, belief)
                         for p in self.probes])


# ---------------------------------------------------------------- probe scores
def expected_info_gain(belief, probe: Probe, n: int, rng) -> float:
    """H(b) − E_y[H(b' | y)] in bits: expected drop in uncertainty about *which model*."""
    w, post = simulate_posteriors(belief, probe, n, rng)
    return float(entropy(belief) - w @ entropy(post))


def decision_similarity(controller: TaskController) -> np.ndarray:
    """Z[j, k] in [0, 1]: how well model j's best push also works if model k is true (and vice
    versa, averaged), relative to k's own best push. Identity when every model needs its own
    push; all ones when one push serves every model. Wide targets make models interchangeable."""
    M = controller.S[controller.best_for_model]            # M[j, k] = P(success | best push for j, model k)
    M = M / np.maximum(np.diag(M)[None, :], 1e-12)
    Z = np.clip(0.5 * (M + M.T), 0.0, 1.0)
    np.fill_diagonal(Z, 1.0)
    return Z


def decision_entropy(p: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Similarity-sensitive entropy (Leinster–Cobbold, order 1) in bits: −Σ_k p_k log2 (Z p)_k.
    Shannon entropy when Z = I; 0 when every model is interchangeable."""
    zp = np.clip(p @ Z.T, 1e-300, None)
    return -np.sum(np.where(p > 0, p * np.log2(zp), 0.0), axis=-1)


def expected_decision_info(belief, probe: Probe, Z: np.ndarray, n: int, rng) -> float:
    """Expected drop in uncertainty about *which push to make* (bits)."""
    w, post = simulate_posteriors(belief, probe, n, rng)
    return float(decision_entropy(belief, Z) - w @ decision_entropy(post, Z))


def expected_task_value(belief, probe: Probe, controller: TaskController, mode: str, n: int, rng) -> float:
    """E_y[V(b'|y)]: success probability if we run `probe` and then push with this controller.

        Σ_θ p(θ) Σ_y p(y | θ, probe) · P(success | push chosen after y, θ)
    """
    w, post = simulate_posteriors(belief, probe, n, rng)
    return float(w @ controller.value(post, mode))


# ---------------------------------------------------------------- registry
REGISTRY: dict[str, type["Strategy"]] = {}


def register(type_name: str) -> Callable:
    def deco(cls):
        cls.type_name = type_name
        REGISTRY[type_name] = cls
        return cls
    return deco


def make(spec, cfg: dict) -> "Strategy":
    """'info_gain' or {name, type, <settings>} -> strategy instance."""
    if isinstance(spec, str):
        spec = {"type": spec}
    spec = dict(spec)
    t = spec.pop("type", None) or spec.get("name")
    if t not in REGISTRY:
        raise KeyError(f"Unknown strategy type '{t}'. Available: {sorted(REGISTRY)}")
    name = spec.pop("name", t)
    return REGISTRY[t](cfg, name, spec)


class Strategy:
    type_name = "base"
    oracle = False                       # if True the trial hands it the true model
    defaults: dict = {"controller": "belief"}

    def __init__(self, cfg: dict, name: str, settings: dict):
        unknown = set(settings) - set(self.defaults)
        if unknown:
            raise KeyError(f"strategy '{name}' ({self.type_name}): unknown setting(s) {sorted(unknown)}; "
                           f"allowed: {sorted(self.defaults)}")
        self.cfg, self.name = cfg, name
        self.settings = {**self.defaults, **settings}
        self.controller = self.settings["controller"]
        self.max_probes = int(cfg["task"]["max_probes"])

    def select_probe(self, belief: np.ndarray, ctx: Context) -> int | None:
        raise NotImplementedError


@register("direct")
class Direct(Strategy):
    def select_probe(self, belief, ctx):
        return None


@register("oracle")
class Oracle(Strategy):
    oracle = True

    def select_probe(self, belief, ctx):
        return None


@register("random_probe")
class RandomProbe(Strategy):
    def select_probe(self, belief, ctx):
        if ctx.probes_done >= self.max_probes:
            return None
        return int(ctx.rng.integers(len(ctx.probes)))


class ScoredStrategy(Strategy):
    """Every probe picker shares one cost rule; only `benefit` differs:

        net(probe) = benefit(probe) − cost_weight · E[effort + state cost](probe)
        run argmax net;  with allow_skip, don't probe if the best net ≤ 0

    cost_weight 0 ignores cost. benefit is in bits for info_gain / decision_info and in
    utility for task_aware, so a matching cost_weight differs: task_aware's natural value is 1.
    """
    defaults = {"controller": "belief", "n_samples": 32, "cost_weight": 0.0, "allow_skip": False}

    def benefit(self, belief, probe, ctx) -> float:
        raise NotImplementedError

    def select_probe(self, belief, ctx):
        if ctx.probes_done >= self.max_probes:
            return None
        net = np.array([self.benefit(belief, p, ctx) for p in ctx.probes])
        lam = float(self.settings["cost_weight"])
        if lam:
            net = net - lam * ctx.expected_costs(belief)
        a = int(np.argmax(net))
        ctx.extra["score"] = float(net[a])
        if self.settings["allow_skip"] and net[a] <= 0:
            return None
        return a


@register("info_gain")
class InfoGain(ScoredStrategy):
    """benefit = expected drop in entropy over the models (bits). Ignores cost by default."""
    def benefit(self, belief, probe, ctx):
        return expected_info_gain(belief, probe, int(self.settings["n_samples"]), ctx.rng)


@register("decision_info")
class DecisionInfo(ScoredStrategy):
    """benefit = expected drop in entropy over decisions (bits). Ignores cost by default."""
    def benefit(self, belief, probe, ctx):
        if "Z" not in ctx.extra:
            ctx.extra["Z"] = decision_similarity(ctx.controller)
        return expected_decision_info(belief, probe, ctx.extra["Z"], int(self.settings["n_samples"]), ctx.rng)


@register("task_aware")
class TaskAware(ScoredStrategy):
    """benefit = reward · (E[success after probe] − E[success now]) (utility).
    Counts cost (cost_weight 1) and skips unprofitable probes by default."""
    defaults = {"controller": "belief", "n_samples": 32, "cost_weight": 1.0, "allow_skip": True}

    def benefit(self, belief, probe, ctx):
        R = float(self.cfg["costs"]["success_reward"])
        key = ("now", ctx.probes_done)          # success if we push now; changes after each probe
        if key not in ctx.extra:
            ctx.extra[key] = float(ctx.controller.value(belief[None], self.controller)[0])
        val = expected_task_value(belief, probe, ctx.controller, self.controller, int(self.settings["n_samples"]),
                                  ctx.rng)
        return R * (val - ctx.extra[key])
