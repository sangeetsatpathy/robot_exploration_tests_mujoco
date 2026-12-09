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

* `success.png`, `utility.png`, `probe_rate.png`, `cost.png`: per strategy vs x, faceted by the second key
* `pick_map.png`: which probe each objective picks in every cell, coloured by the net value it loses (where each objective goes wrong)
* `probe_scores.png`: info gain vs E[success] for every probe
* `heat_utility_A_minus_B.png`: paired utility differences, including every variant vs its default
* `gain_vs_normalized_width.png`: success gain vs target width / prior outcome spread

## Results so far (300 trials per cell)

Utility unless noted (success − cost). "On-grid" = the true block is one of the 9 models.

**Main experiment (`generalized`, on-grid): the pickers choose different probes, and costs decide.**

* *Low noise (×0.5):* at narrow targets every picker chooses **nudge** (reads m²μ directly) and all
  tie. At width 0.8 task_aware switches to the cheaper **drag** (0.96 vs 0.87).
* *Noise ×1:* task_aware and info_gain pick drag, decision_info nudge; within 0.02 except width 0.8.
* *Noise ×2:* the information pickers switch to **lift** (mass only, costly to undo); task_aware
  keeps drag: 0.36 vs 0.22 (width 0.1), 0.43 vs 0.28 (width 0.2), 0.64 vs 0.55 (width 0.4).
* *Noise ×4:* every probe is weak; near `direct` at narrow targets, a tie at width 0.8.
* `pick_map__true_params=grid.png` shows this in one picture.

**Probes that measure the wrong thing (`sensors`, on-grid).** Exact mass/friction readings carry 1.58
bits; a noisy m²μ reading (std 0.06) about 1 bit, but it's what the task needs. Only task_aware picks
m²μ (width 0.1: 0.38 vs 0.24; width 0.2: 0.44 vs 0.28). decision_info correctly downgrades friction
at wider targets but still prefers exact mass, because it doesn't credit hedge pushes.

**Biased sensors (`sensor_mismatch`, `mixed_bias`).**

* An unmodelled bias on the m²μ probe makes the belief confidently wrong: success at width 0.1, on-grid,
  falls from 0.74 (no bias) to 0.09 (bias −0.08), worse than not probing (0.20).
* With biased and unbiased copies side by side (`mixed_bias`), every picker splits ~50/50 between them
  at every bias level: before any data the two look identical under the robot's model. Success falls
  with bias (task_aware at width 0.1: 0.74 → 0.43) because half the time it uses the biased copy.
  Telling them apart needs bias in the robot's model, or learning (see NOTES_FOR_WRITEUP.md).

**Cross factor 1, controller (hedging).** `variant_effects.csv` in each experiment. θ̂ costs info_gain
0.07 and task_aware 0.05 utility on average (`generalized`). The loss peaks at medium width
(width 0.4: info_gain −0.19, task_aware −0.13) and grows with noise. It is small at narrow targets
(no push can cover two models) and when a probe settles the model. In `sensors` it appears once the m²μ
probe is noisy (−0.11 at noise ≥ 0.06). In `sensor_mismatch` hedging matters much more on-grid (−0.10)
than off-grid (−0.02), and most for a positive bias (−0.15 at +0.04).

**Cross factor 2, truth off the grid.** `factor_effects.csv`, factor `physics.true_params`:

| `generalized` | on-grid | off-grid |
|---|---|---|
| task_aware | 0.551 | 0.412 |
| info_gain | 0.521 | 0.410 |
| decision_info | 0.518 | 0.397 |
| oracle (nearest grid model) | 0.896 | 0.498 |
| direct | 0.314 | 0.315 |

* Everything with a model gets much worse; `direct` doesn't change (it never trusted the grid).
* **task_aware's advantage disappears off-grid** (0.030 → 0.002 over info_gain; `sensors`: 0.023 →
  0.002). Planning for the task relies on the model's predictions being right; when no hypothesis is
  exactly right, its edge over plain information gathering vanishes.
* Combined with an unmodelled bias (`sensor_mismatch`), the two errors compound: at bias ±0.08
  off-grid, success is 0.00–0.02, below not probing (0.09).

**Cost attention vs. caring about success (`cost_attention`).** Same settings as `generalized`
(on-grid); the information pickers run with cost_weight 0, 2, 5, 10, 20 (bits per unit cost, with
skipping), task_aware with and without cost. Mean utility over all 20 cells:

| | ignores cost | counts cost |
|---|---|---|
| info_gain | 0.521 | 0.513 at best single weight (0.530 re-tuned per cell in hindsight) |
| decision_info | 0.518 | 0.529 at best single weight (0.553 re-tuned per cell) |
| task_aware | 0.534 | **0.551** (no tuning) |

* Cost attention alone barely helps info_gain: the penalty moves it from nudge to drag at narrow
  low-noise targets, where nudge is needed (0.51 vs 0.63), and at noise ×2 it stays on lift until it
  stops probing altogether.
* Caring about success alone helps a little (0.521 → 0.534); both together help most (0.551).
* A bit of information is worth a lot of success at a narrow target and almost nothing at a wide one,
  so "bits per unit cost" has no fixed exchange rate. task_aware's benefit is already in success
  units, so its cost weight is just 1.

## Known limitations

* Truth is on the candidate grid unless `physics.true_params: continuous`; the truth cross factor shows performance drops sharply, and task_aware loses its edge, when it isn't.
* Myopic: each probe is chosen one step ahead; probe *sets* are not planned jointly.
* Probes are formulas you choose, including how measurement and side effects are linked; check
  conclusions over several probe designs.
* `decision_info` uses one definition of decision similarity (`strategies.decision_similarity`).
* Probe and cost expressions are evaluated as Python/numpy from the config; only use trusted configs.
* The uniform-noise likelihood has a soft edge (so one outlier can't zero out every model); it's not exactly normalised.
* 1-D, rectangular pulses, Coulomb friction only; parameters fixed within a trial.
