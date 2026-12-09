# probex: Is the most informative probe the most useful one?

A small, controlled experiment on exploration under model uncertainty. A robot must push a block
into a target region with **one force pulse**, simulated in MuJoCo. The block's **mass and
friction are unknown**: one of 9 candidate models (3 masses × 3 frictions). Before the push the
robot may run **probes**. Each probe reveals something about the block (noisily), costs effort,
and changes an abstract state that costs something to undo. We compare *how* to choose the probe.

No deep learning: a discrete Bayesian belief over the 9 models and expected-value planning.
Ideas for later are in [EXTENSIONS.md](EXTENSIONS.md).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests -q                                   # 28 tests, ~25 s
python scripts/sanity_check.py                              # MuJoCo vs analytic physics
python scripts/demo_trial.py --trial 1                      # one block, every strategy
python scripts/run_experiment.py --config configs/quick.yaml        # ~5 s smoke test
python scripts/run_experiment.py --config configs/generalized.yaml  # ~1 min on 4 cores
python scripts/plot_results.py results/generalized

bash scripts/reproduce_all.sh                               # everything in the report, ~12 min on 4 cores
```

Results land in `results/<experiment.name>/`: `trials.csv`, `probe_scores.csv`, `cells.csv`, the
resolved `config.yaml`, and `plots/`. Re-run any experiment from its saved config:
`python scripts/run_experiment.py --config results/generalized/config.yaml`.

## One trial

```
true (m, μ) drawn (same block for every strategy)
belief ← uniform over 9 models;  state ← starting values
up to task.max_probes times:
    probe ← strategy.select_probe(belief)            ← the ONLY strategy-specific step
    reading from the true block (TRUE noise); belief ← Bayes update (robot's ASSUMED noise)
    pay its effort; add its state change
pay state_cost to undo the state
push ← controller(belief)                           full belief (default) or θ̂ (controller: map)
simulate the push on the true block in MuJoCo → success if it stops in the target
utility = success_reward · success − effort − state_cost
```

MuJoCo only simulates the task push: once per (push, candidate model) up front, cached, plus the
true push in each trial. Probes are formulas.

## Probes and state

```yaml
probes:
  - name: lift                                # 15 N upward for 0.2 s
    measures: "15/m - g"                      # any expression in m, mu, g
    noise: {std: 0.5, dist: gaussian, bias: 0.0}
    assumed: {bias: 0.0}                      # robot's noise model (defaults to the true one)
    state_change: {height: "0.02*(15/m - g)"} # added to the state; may depend on m, mu
    effort: 0.03

state: {height: 0.0, displacement: 0.0}       # your variables and starting values
state_cost: "0.5*height + 0.5*displacement"   # cost to undo, paid once before the push
```

* **Reading:** the expression at the true (m, μ) plus noise. Noise shapes: `gaussian`, `laplace`,
  `student_t` (heavy tails; set `df`), `uniform`, always given by their std, plus an optional `bias`.
  `sensing.noise_scale` multiplies every probe's std.
* **True vs assumed:** readings use the true noise model; the robot's likelihood, and the readings
  it imagines when planning, use `assumed`. Making them differ tests a wrong sensor model.
* **State:** abstract variables, unrelated to the task. Changes may depend on (m, μ), so before
  probing the robot only knows the state *predicted under each model*. Strategies plan with the
  expected undo cost.

The default probes (in `src/probex/config.py`), and the physics each formula stands for:

| probe | reads | reveals | state change |
|---|---|---|---|
| lift (15 N up, 0.2 s) | vertical acceleration F/m − g | mass | height 0.02·(15/m − g) |
| tilt (surface at 20°) | sliding acceleration g(sin20° − μ cos20°) | friction | slides 0.125 × that acceleration |
| drag (slow pull) | pulling force μmg | mass × friction | 5 cm |
| nudge (1 N·s impulse) | slide distance 1/(2g m²μ) | m²μ, what the task needs | that distance |

## Strategies (`src/probex/strategies.py`)

| type | benefit of a probe | default cost handling |
|---|---|---|
| `direct` | never probes: hedged push on the prior | n/a |
| `random_probe` | probes uniformly at random | n/a |
| `info_gain` | expected drop in entropy over the 9 models (bits) | ignores cost, always probes |
| `decision_info` | expected drop in entropy over *decisions* (bits) | ignores cost, always probes |
| `task_aware` | reward × (E[success after probe] − E[success now]) | counts cost, skips if not worth it |
| `oracle` | told the true model, never probes (upper bound) | n/a |

**One cost rule for every picker.** `info_gain`, `decision_info` and `task_aware` all choose

    argmax over probes of   benefit(probe) − cost_weight × E[effort + state cost](probe)

and with `allow_skip: true` they don't probe when that is ≤ 0. Only the benefit differs. The
defaults are `cost_weight: 0, allow_skip: false` for the information pickers and `cost_weight: 1,
allow_skip: true` for task_aware (its benefit is already in utility units, so 1 is the natural
weight). Settings for these three: `controller`, `n_samples`, `cost_weight`, `allow_skip`. The
others take only `controller`.

**Same type, different settings:** list named variants in `experiment.strategies`:

```yaml
strategies:
  - direct
  - info_gain
  - {name: info_gain_c5,      type: info_gain,  cost_weight: 5, allow_skip: true}
  - {name: task_aware_nocost, type: task_aware, cost_weight: 0, allow_skip: false}
  - {name: task_aware_map,    type: task_aware, controller: map}
```

**How the benefits differ.** All three imagine readings the same way: for each model, sample
readings from the assumed noise model, compute each posterior, and average. They differ only in how
they score those posteriors:

* `info_gain`: how uncertain am I about the model? (Shannon entropy)
* `decision_info`: how uncertain am I about which push to make? A similarity-sensitive entropy,
  −Σₖ pₖ log₂(Z p)ₖ, where Z[j,k] measures how well model j's best push also works for model k.
  It equals Shannon entropy when every model needs its own push, and 0 when one push serves all.
* `task_aware`: how much more likely is the push I'd make to succeed?

**Controller.** `belief` (default) picks the push maximising Σ_θ b(θ)·P(success | push, θ), and can
choose a hedge that covers several models. `map` pushes as if the most likely model were certain.

### Controlled comparison

* Same readings, Bayes update, controller and costs for every strategy; only the probe choice differs.
* **Common random numbers:** the true block and the noise at each step depend only on
  `(seed, trial, stage)`, so strategies face identical blocks and noise. Compare them with paired
  differences (`analysis.paired_diff`).
* `probe_scores.csv` scores every probe at the prior on every objective, in every sweep cell;
  `plots/objective_picks.csv` shows which probe each objective picks and the net value that loses
  compared with the best probe. This answers "which objective finds the useful probe?" without
  trial noise.

## Code map

```
config.py      defaults (incl. the 4 default probes), YAML loading, --set overrides, sweeps
env.py         MuJoCo block + one task push
models.py      9 candidate models, task-push grid, cached prediction table (final positions)
controller.py  P(success | push, model) matrix; belief -> push (full belief or θ̂)
noise.py       noise shapes: sample readings, score likelihoods
state.py       state variables and their undo cost
probes.py      probes from the config: readings, likelihoods, imagined readings, state changes
belief.py      Bayes update, entropy, "imagine running this probe"
strategies.py  probe-choosing strategies + named variants
trial.py       one block, one strategy
experiment.py  sweep cells × strategies × trials -> CSVs (parallel)
analysis.py    CSVs -> summaries, tables, plots
```

Each module only imports modules listed above it. `scripts/` holds thin wrappers;
`scripts/demo_trial.py` (about 40 lines) is the whole pipeline in miniature.

## Experiments (`configs/`)

Each experiment has one main question. Two **standard cross factors** are added where they matter,
so their effects can be read off every experiment instead of in separate tests:

* **controller:** full belief vs θ̂, via `*_map` strategy variants;
* **truth:** on the 9-model grid vs anywhere in between, via `physics.true_params: [grid, continuous]`.

| config | main question | sweep | cross factors |
|---|---|---|---|
| `generalized` | which probe picker finds the useful probe? | target width × noise | controller, truth |
| `sensors` | does info gain pick a probe that measures the wrong thing? | target width × m²μ-probe noise | controller, truth |
| `sensor_mismatch` | what if a probe is biased and the robot doesn't know? | bias × target width | controller, truth |
| `mixed_bias` | can pickers tell a biased probe from an identical unbiased one? | bias × target width | |
| `cost_attention` | separates "pays attention to cost" from "judges probes by task success" | target width × noise | cost_weight variants |
| `quick` | smoke test | | |

## Changing things

Override from YAML or the command line with dotted keys: `--set key=value`, values parsed as YAML.
List entries are indexed by number: `--set probes.3.noise.std=0.05`.

| want to change | key(s) |
|---|---|
| uncertain parameters | `physics.masses`, `physics.frictions` |
| truth on/off the grid | `physics.true_params: grid \| continuous` |
| probes | `probes: [{name, measures, noise, assumed, state_change, effort}]` |
| state / undo cost | `state: {...}`, `state_cost: "..."` |
| noise level of all probes | `sensing.noise_scale` |
| target | `task.target`, `task.target_width` |
| probes per trial | `task.max_probes` (chosen one at a time, each after seeing the last result) |
| task push grid | `task.push_forces`, `task.push_durations` |
| force noise on the push | `physics.actuation_noise` |
| strategies / variants | `experiment.strategies` |
| sweep | `experiment.sweep: {dotted.key: [values], ...}` (cartesian product) |

**New strategy type:** subclass `Strategy` (or `ScoredStrategy` for "argmax of a score"), add any
settings to `defaults`, and decorate with `@register("type_name")`.

**New environment or learned model:** strategies only see probes and the `PredictionTable`. Change
`env.py` / `models.py` for different physics, or replace the table with a learned dynamics model.

## Plots and tables (`scripts/plot_results.py`)

The first sweep key is the x-axis and the second the panel/row. Every further key (e.g. `true_params`)
gets its own copy of each figure, with the value in the file name: `utility__true_params=continuous.png`.

Tables (whole experiment):

* `summary.csv`: success, utility, cost, probe rate, most-used probe, per strategy per cell
* `factor_effects.csv`: **main effects**, each strategy's mean utility at each level of each sweep factor
* `variant_effects.csv`: each named variant vs its default (e.g. task_aware_map − task_aware), overall and per factor level
* `objective_picks.csv`: the probe each objective picks per cell, and the net value it gives up
* `probe_choice.csv`: how often each strategy ran each probe

Figures (per combination of extra factors):
NOTE (a lot of these figures are not useful and are AI slop -- had to curate which ones were interesting for the writeup)
* `success.png`, `utility.png`, `probe_rate.png`, `cost.png`: per strategy vs x, faceted by the second key
* `pick_map.png`: which probe each objective picks in every cell, coloured by the net value it loses (where each objective goes wrong)
* `probe_scores.png`: info gain vs E[success] for every probe
* `heat_utility_A_minus_B.png`: paired utility differences, including every variant vs its default
* `gain_vs_normalized_width.png`: success gain vs target width / prior outcome spread

## Results so far (300 trials per cell)
read writeup

## Known limitations

* Truth is on the candidate grid unless `physics.true_params: continuous`; the truth cross factor shows performance drops sharply, and task_aware loses its edge, when it isn't.
* Each probe is chosen one at a time. we might want to choose multiple at once in real life. Extension maybe.
* Probes are formulas you choose, including how measurement and side effects are linked; need to check
  conclusions over several probe designs.
* `decision_info` uses one definition of decision similarity (`strategies.decision_similarity`).
* 1-D, rectangular pulses, Coulomb friction only; parameters fixed within a trial.
