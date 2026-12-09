# Notes for the write-up

Points to address when writing the report. Added as they come up.

## How we score a trial: success vs utility

Every trial records:

- `success`: did the block stop inside the target?
- `cost`: effort of the probe that was run + the cost of the state change it actually caused
  (computed with the true mass and friction)
- `utility = success_reward × success − cost` (success_reward = 1, so cost is in "fraction of a success")

**The choice of metric changes the conclusions.**

- **Judged on success alone,** probing is free. Cost-aware strategies can only tie or lose, because
  they're penalized for something the score ignores. Example (`cost_attention`, width 0.1, noise ×2):
  task_aware without cost 0.41 success vs task_aware with cost 0.40, but utility 0.29 vs 0.36.
- **Judged on utility,** the result depends on how cost is priced against success. Cost and reward
  are in the same units only because we chose success_reward = 1 and set the efforts by hand.

To discuss in the report:

- Which metric is primary, and why. Current plan: lead with utility (matches "count the cost of
  probing"), always show success next to it so readers can see whether a strategy wins by succeeding
  more or by spending less.
- Strategies should be judged consistently with how they're scored: if the metric is success only,
  cost-aware strategies should run with cost_weight 0.
- Sensitivity: how rankings change as probe costs scale (e.g. multiply every effort and the state
  cost by 0, 0.5, 1, 2).
- Other possible scores for later: miss distance, a soft score instead of hit/miss, risk measures
  (worst-case or variance), success under a fixed probing budget.

## Detecting probes with no hope of helping (upper bound on a probe's value)

Idea (Sangeet): the robot should recognise when a measurement *cannot* tell it what it needs, however
precise the reading is. That means an upper bound on what a reading can contribute.

- **Information ceiling:** a probe that reads h(θ) can give at most H(h(θ)) bits, the entropy of the
  measured quantity under the prior. An exact mass reading gives at most log2 3 = 1.58 bits, because it
  can never separate frictions.
- **Task-value ceiling:** the success you'd get if h(θ) were known exactly (noise → 0). In `sensors`,
  even a perfect mass reading only reaches ~0.33 success at narrow targets, while a perfect m²μ reading
  reaches the oracle. This ceiling can be computed with the existing code by setting a probe's noise ≈ 0.
- Story for the report: info gain ranks probes by how much they *can* reduce uncertainty, but the
  relevant ceiling is how much they can improve the *decision*. A probe can have a high information
  ceiling and a low task ceiling (exact mass), which is exactly when info gain is misled.

## Biased sensors: telling biased probes from unbiased ones

- In the zero-shot setting an **unmodelled** bias is invisible to every strategy: they rate probes
  using the robot's assumed noise model, so a biased probe and an identical unbiased one look the same
  before any data. To tell them apart the robot needs either
  (a) bias as an uncertain parameter it reasons about (e.g. a latent bias in θ, or a wider/robust
      assumed noise model), so a probe with possible bias is worth less, or
  (b) experience.
- **For the sequential course (future):** the robot should *learn* each sensor's bias from repeated
  readings and outcomes (e.g. a bias term estimated jointly with mass and friction), and down-weight
  sensors it learns are unreliable.

## Experiment design: combinations, not isolated tests

Idea (Sangeet): factors like the controller (full belief vs θ̂), model misspecification (off-grid
truth) and sensor bias probably interact, so they should be crossed with the main experiments, not
tested alone. Implemented as standard cross factors in `generalized`, `sensors`, `sensor_mismatch`;
`factor_effects.csv` and `variant_effects.csv` give main effects and interactions.

Findings from the crossing worth reporting:

- **task_aware's advantage disappears off-grid** (`generalized`: +0.030 over info_gain on-grid,
  +0.002 off-grid; `sensors`: +0.023 → +0.002). Planning for the task relies on the model's
  predictions; when no hypothesis is exactly right, the edge vanishes. Possibly the most important
  caveat in the report.
- **Hedging matters most at medium target widths,** and much more on-grid than off-grid when the
  sensor is biased (`sensor_mismatch`: −0.10 vs −0.02).
- **Errors compound:** unmodelled sensor bias + off-grid truth drives success below not probing.

`relative_noise` (nudge noise × drag noise) was dropped: it mostly restated `sensors` and
`cost_attention`, and where the best-probe boundary fell depended on hand-picked probe numbers.
Lesson from it: check which probes actually compete (the pick maps show this) before choosing what
to sweep; its first design varied lift, which drag dominated everywhere, so lift's noise changed nothing.

## Confound in the main comparison

In the default strategy list, info_gain / decision_info ignore cost while task_aware counts it, so
"task_aware beats info_gain" mixes two effects: judging probes by success, and paying attention to
cost. `cost_attention` separates them. The report should either present that 2×2, or compare like
with like (all cost-blind or all cost-aware).
