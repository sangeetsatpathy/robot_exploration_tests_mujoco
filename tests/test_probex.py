"""Fast checks of the core pieces. Run:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from probex import belief as B  # noqa: E402
from probex import strategies as S  # noqa: E402
from probex.config import load_config, sweep_cells  # noqa: E402
from probex.controller import TaskController  # noqa: E402
from probex.env import BlockSlideSim, analytic_distance  # noqa: E402
from probex.models import build_table  # noqa: E402
from probex.noise import NoiseModel  # noqa: E402
from probex.probes import build_probes  # noqa: E402
from probex.state import StateModel  # noqa: E402
from probex.trial import run_trial  # noqa: E402

SMALL = ["physics.masses=[0.8,1.25]", "physics.frictions=[0.2,0.3]",
         "task.push_forces={logspace: [1, 60, 40]}", "task.push_durations=[0.1]"]
STATE = ["state={height: 0.0, displacement: 0.0}", 'state_cost="2*height + 1*displacement"']
TWO = ('probes=[{name: lift, measures: "15/m - g", noise: {std: 0.5}, state_change: {height: "0.1/m"}, effort: 0.03},'
       ' {name: nudge, measures: "1/(2*g*m**2*mu)", noise: 0.03, state_change: {displacement: 0.2}, effort: 0.01}]')


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return str(tmp_path_factory.mktemp("c"))


def make(cache, extra=(), small=True):
    cfg = load_config(None, (SMALL if small else []) + [f"experiment.cache_dir={cache}", *extra])
    sim = BlockSlideSim(cfg["physics"])
    table = build_table(cfg, sim, verbose=False)
    state = StateModel(cfg)
    return cfg, sim, table, TaskController(table, cfg), build_probes(cfg, table.models, state), state


def ctx_for(cfg, table, ctrl, probes, state):
    return S.Context(cfg, table, ctrl, probes, state, np.random.default_rng(0))


class FirstProbe(S.Strategy):
    """Test helper: always runs probe 0 once."""
    type_name = "first_probe"

    def select_probe(self, b, ctx):
        return 0 if ctx.probes_done == 0 else None


# ------------------------------------------------------------------ physics
def test_mujoco_matches_analytic():
    sim = BlockSlideSim(load_config()["physics"])
    for m, mu, F, T in [(1.0, 0.25, 10, 0.2), (0.8, 0.2, 20, 0.05), (1.25, 0.3, 8, 0.3)]:
        assert sim.push(m, mu, F, T) == pytest.approx(analytic_distance(m, mu, F, T), rel=0.01)


def test_force_below_static_friction_does_not_move():
    assert abs(BlockSlideSim(load_config()["physics"]).push(1.25, 0.3, 2.0, 0.4)) < 1e-3


# ------------------------------------------------------------------ noise
@pytest.mark.parametrize("dist", NoiseModel.DISTS)
def test_noise_has_requested_std_and_bias(dist):
    x = NoiseModel(dist, bias=0.3, df=5.0).sample(2.0, np.random.default_rng(0), size=200_000)
    assert x.mean() == pytest.approx(0.3, abs=0.03) and x.std() == pytest.approx(2.0, rel=0.03)


@pytest.mark.parametrize("dist", NoiseModel.DISTS)
def test_noise_logpdf_integrates_to_one(dist):
    z = np.linspace(-30, 30, 200_001)
    tol = 0.06 if dist == "uniform" else 0.01      # uniform has a deliberately soft edge
    trap = getattr(np, "trapezoid", None) or np.trapz   # numpy >= 2 renamed trapz
    assert trap(np.exp(NoiseModel(dist, df=5.0).logpdf(z, 1.5)), z) == pytest.approx(1.0, abs=tol)


# ------------------------------------------------------------------ probes + belief
def test_default_config_builds_and_probe_formulas(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, small=False)
    assert [p.name for p in probes] == ["lift", "tilt", "drag", "nudge"]
    M = table.models
    np.testing.assert_allclose(probes[0].pred[:, 0], 15 / M.masses - 9.81)
    np.testing.assert_allclose(probes[3].delta_pred["displacement"], 1 / (2 * 9.81 * M.masses**2 * M.frictions))


def test_bayes_update_concentrates_on_truth(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, ['probes=[{name: m2mu, measures: "m**2*mu", noise: 0.001}]'])
    p, rng = probes[0], np.random.default_rng(0)
    for k in range(len(table.models)):
        obs = p.observe(table.models.masses[k], table.models.frictions[k], rng)
        b = B.update(B.initial_belief(cfg, len(table.models)), p.loglik(obs))
        assert np.argmax(b) == k and b[k] > 0.9


def test_sensor_bias_misleads_only_when_unmodelled(cache):
    s = 'probes=[{name: m, measures: "m", noise: {std: 0.01, bias: 0.4}, assumed: {bias: %s}}]'
    cfg, _, table, _, known, _ = make(cache, [s % 0.4])
    _, _, _, _, unknown, _ = make(cache, [s % 0.0])
    for probes, right in [(known, True), (unknown, False)]:
        obs = probes[0].observe(0.8, 0.2, np.random.default_rng(0))
        b = B.update(B.initial_belief(cfg, len(table.models)), probes[0].loglik(obs))
        assert (table.models.masses[np.argmax(b)] == 0.8) == right


def test_entropy_and_decision_entropy_limits():
    p = np.full(4, 0.25)
    assert B.entropy(p) == pytest.approx(2.0)
    assert S.decision_entropy(p, np.eye(4)) == pytest.approx(2.0)          # Z = I -> Shannon
    assert S.decision_entropy(p, np.ones((4, 4))) == pytest.approx(0.0)     # all interchangeable
    assert S.decision_entropy(p, np.kron(np.eye(2), np.ones((2, 2)))) == pytest.approx(1.0)


# ------------------------------------------------------------------ controller
def test_controller_picks_correct_push_when_model_known(cache):
    cfg, sim, table, ctrl, probes, state = make(cache)
    K = len(table.models)
    for mode in ["belief", "map"]:
        for k in range(K):
            a, ev = ctrl.choose(np.eye(K)[k], mode)
            assert ev > 0.5 and abs(table.final[a, k] - ctrl.target) <= ctrl.half_w


def test_ties_broken_toward_target_centre(cache):
    """With a wide target many pushes succeed for a known model; the chosen one should aim at the
    centre, not just reach the edge."""
    cfg, sim, table, ctrl, probes, state = make(cache, ["task.target_width=0.8"])
    for k in range(len(table.models)):
        for mode in ["belief", "map"]:
            a, _ = ctrl.choose(np.eye(len(table.models))[k], mode)
            assert abs(table.final[a, k] - ctrl.target) < 0.1


def test_full_belief_controller_never_worse_than_point_estimate(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, ["task.target_width=0.6"])
    beliefs = np.random.default_rng(0).dirichlet(np.ones(len(table.models)), size=500)
    assert np.all(ctrl.value(beliefs, "belief") >= ctrl.value(beliefs, "map") - 1e-12)


# ------------------------------------------------------------------ probe scores
def test_info_gain_bounded_and_value_of_information_nonnegative(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, STATE + [TWO])
    K, b0 = len(table.models), B.initial_belief(cfg, len(table.models))
    v0 = float(ctrl.value(b0[None])[0])
    for p in probes:
        assert -0.05 <= S.expected_info_gain(b0, p, 64, np.random.default_rng(1)) <= np.log2(K) + 1e-9
        assert S.expected_task_value(b0, p, ctrl, "belief", 64, np.random.default_rng(1)) >= v0 - 0.02


def test_decision_info_ignores_task_irrelevant_distinctions(cache):
    """Target so wide one push serves every model: no decision information, though a mass
    reading still carries ordinary information."""
    cfg, sim, table, ctrl, probes, state = make(cache, ["task.target_width=50",
                                                        'probes=[{name: m, measures: "m", noise: 0.01}]'])
    b0, Z = B.initial_belief(cfg, len(table.models)), S.decision_similarity(ctrl)
    assert S.expected_info_gain(b0, probes[0], 64, np.random.default_rng(0)) > 0.9
    assert S.expected_decision_info(b0, probes[0], Z, 64, np.random.default_rng(0)) == pytest.approx(0, abs=1e-9)


def test_task_aware_picks_task_relevant_probe_info_gain_picks_precise_one(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, [
        "task.target_width=0.4",
        'probes=[{name: mass, measures: "m", noise: 0.005, effort: 0.05},'
        ' {name: m2mu, measures: "m**2*mu", noise: 0.06, effort: 0.05}]'], small=False)
    b0 = B.initial_belief(cfg, len(table.models))
    ig = S.make("info_gain", cfg).select_probe(b0, ctx_for(cfg, table, ctrl, probes, state))
    ta = S.make("task_aware", cfg).select_probe(b0, ctx_for(cfg, table, ctrl, probes, state))
    assert probes[ig].name == "mass" and probes[ta].name == "m2mu"


# ------------------------------------------------------------------ state + costs
def test_state_changes_and_expected_cost(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, STATE + [TWO])
    lift, nudge = probes
    M = table.models
    np.testing.assert_allclose(lift.delta_pred["height"], 0.1 / M.masses)
    assert lift.delta_true(0.8, 0.2) == {"height": pytest.approx(0.125)}
    c = ctx_for(cfg, table, ctrl, probes, state).expected_costs(B.initial_belief(cfg, len(M)))
    assert c[0] == pytest.approx(0.03 + 2 * np.mean(0.1 / M.masses))
    assert c[1] == pytest.approx(0.01 + 0.2)


def test_trial_charges_effort_and_state_cost(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, STATE + [TWO, "physics.masses=[0.8]", "physics.frictions=[0.2]"])
    r = run_trial(cfg, table, ctrl, probes, state, sim, FirstProbe(cfg, "first_probe", {}), 0)
    assert r["state_height"] == pytest.approx(0.125)
    assert r["state_cost"] == pytest.approx(0.25) and r["cost"] == pytest.approx(0.28)


def test_undeclared_state_variable_is_rejected(cache):
    with pytest.raises(KeyError):
        make(cache, ['probes=[{name: x, measures: "m", noise: 0.1, state_change: {heigth: 1.0}}]'])


# ------------------------------------------------------------------ strategies + trials + config
def test_common_random_numbers(cache):
    cfg, sim, table, ctrl, probes, state = make(cache)
    recs = [run_trial(cfg, table, ctrl, probes, state, sim, S.make(n, cfg), 5) for n in ["direct", "info_gain", "oracle"]]
    assert len({(r["true_mass"], r["true_mu"]) for r in recs}) == 1


def test_all_strategies_and_variants_run(cache):
    cfg, sim, table, ctrl, probes, state = make(cache, ["task.max_probes=2"])
    specs = list(S.REGISTRY) + [{"name": "ta_map", "type": "task_aware", "controller": "map"},
                                {"name": "ig_costly", "type": "info_gain", "cost_weight": 3.0, "n_samples": 8}]
    for spec in specs:
        r = run_trial(cfg, table, ctrl, probes, state, sim, S.make(spec, cfg), 0)
        assert isinstance(r["success"], bool) and r["cost"] >= 0
    assert S.make(specs[-2], cfg).name == "ta_map"


def test_shared_cost_rule_and_skip(cache):
    """Every picker: argmax benefit − cost_weight·cost; with allow_skip, no probe if that is ≤ 0."""
    cfg, sim, table, ctrl, probes, state = make(cache, STATE + [TWO])
    b0 = B.initial_belief(cfg, len(table.models))
    pick = lambda spec: S.make(spec, cfg).select_probe(b0, ctx_for(cfg, table, ctrl, probes, state))  # noqa: E731
    assert pick({"type": "info_gain", "cost_weight": 1e6, "allow_skip": True}) is None    # cost dominates -> skip
    assert pick({"type": "info_gain", "cost_weight": 1e6, "allow_skip": False}) is not None
    assert pick({"type": "decision_info", "cost_weight": 1e6, "allow_skip": True}) is None
    # cost-blind task_aware always probes, choosing the probe with the highest expected success
    ctx = ctx_for(cfg, table, ctrl, probes, state)
    vals = [S.expected_task_value(b0, p, ctrl, "belief", 32, np.random.default_rng(9)) for p in probes]
    a = pick({"type": "task_aware", "cost_weight": 0, "allow_skip": False})
    assert a is not None and vals[a] >= max(vals) - 0.05
    assert S.make("task_aware", cfg).settings["cost_weight"] == 1.0                       # default counts cost
    assert S.make("info_gain", cfg).settings["cost_weight"] == 0.0                        # default ignores it
    del ctx


def test_experiment_and_analysis_with_three_sweep_factors(cache, tmp_path):
    """End to end: a tiny run with 3 sweep keys (incl. a string factor) and a named variant."""
    from probex.analysis import make_all
    from probex.experiment import run_experiment
    cfg = load_config(None, SMALL + [
        f"experiment.cache_dir={cache}", "experiment.n_trials=3", "experiment.probe_score_samples=8",
        "experiment.strategies=[direct, {name: ta_map, type: task_aware, controller: map, n_samples: 4},"
        " {type: task_aware, n_samples: 4}]",
        "experiment.sweep={task.target_width: [0.1, 0.4], sensing.noise_scale: [1, 2],"
        " physics.true_params: [grid, continuous]}"])
    out = run_experiment(cfg, tmp_path / "run")
    plots = make_all(out)
    names = {p.name for p in plots.iterdir()}
    assert {"factor_effects.csv", "variant_effects.csv", "probe_choice.csv", "objective_picks.csv"} <= names
    assert "utility__true_params=continuous.png" in names and "pick_map__true_params=grid.png" in names
    import pandas as pd
    v = pd.read_csv(plots / "variant_effects.csv")
    assert set(v.variant) == {"ta_map"} and "physics.true_params" in set(v.factor)


def test_bad_strategy_settings_and_config_keys():
    cfg = load_config()
    with pytest.raises(KeyError):
        S.make({"type": "info_gain", "allwo_skip": False}, cfg)    # typo in a setting name
    with pytest.raises(KeyError):
        S.make("not_a_strategy", cfg)
    with pytest.raises(KeyError):
        load_config(None, ["task.target_widht=0.1"])
    cfg = load_config(None, ["probes.3.noise.std=0.5",
                             "experiment.sweep={task.target_width: [0.1, 0.2], sensing.noise_scale: [1, 2, 3]}"])
    assert cfg["probes"][3]["noise"]["std"] == 0.5 and len(sweep_cells(cfg)) == 6
