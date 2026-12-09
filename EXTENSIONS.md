# Potential extensions

Ideas raised while designing this project, grouped by theme. Status: ✓ supported, ◐ partly, ○ new work.

## State, cost and safety

| idea | status | notes |
|---|---|---|
| **Noise on state changes** | ○ | Each `state_change` gets an optional noise term, so the robot is unsure of the state even given θ. Currently all state uncertainty comes from θ. |
| **Safety limits on state** | ○ | Declare unsafe regions (e.g. `height <= 0.5`). Under uncertainty the constraint must be over the belief: a *chance constraint* (P(unsafe) ≤ δ) or a *robust* one (no plausible model ends unsafe). Report how often the true state went unsafe and what the constraint cost in success. (Sangeet is deciding on the formulation.) |
| Other state update rules | ○ | Multiplicative or "set to" changes, in addition to additive ones. |
| State that affects the task | ○ | Part of the state feeds into the task (e.g. where the block is). Fits a *sequential* setting with several pushes along a course and no reset, rather than the current zero-shot setup. See "Sequential setting". |
| Random probe costs | ○ | Each probe's effort is uncertain (drawn per trial); the robot plans with expected cost. |

## Noise models

| idea | status | notes |
|---|---|---|
| **More noise distributions** | ○ | True noise only needs a sampler; assumed noise needs a density. Options: (a) any `scipy.stats` distribution by name, scaled to the requested std; (b) mixtures, e.g. 95% small + 5% large outliers; (c) empirical noise from a list of samples or a data file: resample for the true noise, use a kernel density estimate for the assumed one. |
| Heavy tails on single readings | ◐ | Laplace / Student-t / uniform are available. Earlier tests averaged 30 readings per probe, which hid the shape; single-reading probes (the current setup) should show it. Not yet run. |
| Other sensor-model errors | ◐ | Bias is tested (`sensor_mismatch`). Also possible: wrong noise level (over/under-confident), wrong shape, drifting bias. |

## Which probes and how many

| idea | status | notes |
|---|---|---|
| Sequential (adaptive) probing | ✓ | `task.max_probes > 1`: each probe chosen after seeing the previous result; task_aware stops when another isn't worth it. Greedy (one step ahead). |
| **Batch (non-adaptive) probe sets** | ○ | Score every combination of probes together, with total cost, and run the best set. Finds pairs weak alone but strong together (m and μ → m²μ). Experiment: single vs. adaptive sequence vs. batch at equal cost. |
| Non-myopic planning | ○ | Plan several probes ahead instead of one step. |

## Exploration objectives

| idea | status | notes |
|---|---|---|
| Alternative decision-focused definitions | ○ | E.g. entropy of the optimal push on a coarsened action grid, or decision-theoretic ("H-") entropy. (H-entropy with the task loss reduces exactly to task_aware's value of information.) Current `decision_info` misses partial-success hedging. |
| Fisher information (ASID-style) | ○ | Removed for now: with 9 discrete models, exact information gain is cheap, and the local approximation over-rewarded very precise single-parameter readings. Worth revisiting with continuous parameters or learned models, where exact entropy isn't tractable. |
| Disagreement (prediction spread) | ○ | Stand-in for ensemble-disagreement explorers; a cruder version of info gain. |
| Relative-noise boundary from first principles | ○ | Predict analytically how much noise a fully task-relevant probe (reads m²μ) can tolerate before a partially relevant one (reads μ·m or mass) is better, then check against simulation. A general result, unlike the dropped `relative_noise` sweep, which only described one hand-built probe set. |
| Robust / worst-case exploration | ○ | Maximise worst-case success over models, or minimise worst-case regret. |
| "Practice swing" heuristic | ○ | Probe with a scaled-down copy of the planned push. Needs a probe whose reading depends on the push. |
| Plan with θ̂, act with full belief | ○ | Probe scoring assumes the θ̂ controller; the final push uses the full belief. (Judged low priority.) |

## Probe design

| idea | status | notes |
|---|---|---|
| **Robustness over probe designs** | ○ | Probes are formulas you choose, including how measurement and side effects are linked, which could be tuned toward any result. Report conclusions over several, or randomly generated, probe libraries. |
| Simulation-grounded probes | ○ | Optional: run a probe protocol (lift, tilt, drag) in MuJoCo and read out a quantity, instead of a formula. Only for realism checks. |

## Uncertainty model

| idea | status | notes |
|---|---|---|
| Truth between grid points | ✓ | Now a cross factor (`physics.true_params`) in the main experiments. Performance drops sharply and task_aware loses its edge; worth a closer look (finer grids, continuous beliefs). |
| Continuous parameters / larger grids | ○ | Particle filter or a finer grid instead of 9 models. |
| Prior learned across trials | ○ | Trials are independent now; a population prior over blocks could be learned (hierarchical Bayes). |
| Results in dimensionless terms | ◐ | `gain_vs_normalized_width.png` plots against width / prior outcome spread. Extend: run several grids and check whether the curves collapse. |

## Sequential setting (the full "golf course")

| idea | status | notes |
|---|---|---|
| Several pushes along a course | ○ | No reset between pushes; each push is also an observation. Exploration and acting interleave. |
| Informative first attempt (dual control) | ○ | The first push both makes progress and gathers information (e.g. aim short on purpose, then correct). Is a dedicated probe ever better than a clever first attempt? |
| Parameters that change mid-course | ○ | People add or remove objects between pushes; friction drifts. The belief must track change (e.g. a hidden Markov model). |
| Noisy cues about what changed | ○ | A person walking by or an audio cue hints at which source (mass vs friction) caused a miss, without certainty. |

## Next quarter (mentor's suggestions)

| idea | status | notes |
|---|---|---|
| Learned dynamics models | ○ | Replace the 9-model prediction table with a learned model; same strategies and evaluation. |
| Learned exploration policies (ASID-style) | ○ | Compare against these baselines. |

## Applications and tooling

| idea | status | notes |
|---|---|---|
| Drone / aircraft with changing inertia | ○ | Sangeet's longer-term interest; needs safe exploration. |
| MuJoCo viewer replay | ○ | Script to watch a task push, for checking the physics visually. |
