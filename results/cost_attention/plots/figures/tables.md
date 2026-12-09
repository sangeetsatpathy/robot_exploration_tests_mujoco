# cost_attention tables (real outcomes, on-grid, 300 trials per setting)

## Mean utility over 20 settings

| picker | ignores cost | counts cost, best single λ > 0 | any λ, re-tuned per setting |
| --- | --- | --- | --- |
| info_gain | 0.521 | 0.513 | 0.530 |
| decision_info | 0.518 | 0.529 | 0.553 |
| task_aware | 0.534 | 0.551 |  |

## Mean utility by cost weight

| strategy | λ | mean utility | mean success | mean cost |
| --- | --- | --- | --- | --- |
| info_gain | 0 | 0.521 | 0.607 | 0.086 |
| info_gain | 2 | 0.513 | 0.578 | 0.065 |
| info_gain | 5 | 0.513 | 0.578 | 0.065 |
| info_gain | 10 | 0.496 | 0.539 | 0.044 |
| info_gain | 20 | 0.473 | 0.496 | 0.023 |
| decision_info | 0 | 0.518 | 0.625 | 0.108 |
| decision_info | 2 | 0.524 | 0.609 | 0.085 |
| decision_info | 5 | 0.529 | 0.598 | 0.068 |
| decision_info | 10 | 0.519 | 0.552 | 0.034 |
| decision_info | 20 | 0.456 | 0.477 | 0.020 |
| task_aware | 0 | 0.534 | 0.642 | 0.109 |
| task_aware | 1 | 0.551 | 0.616 | 0.065 |

## Probe run by each variant (most common), per setting

| width | noise | info_gain | info_gain_c2 | info_gain_c5 | info_gain_c10 | info_gain_c20 | task_aware_nocost | task_aware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | ×0.5 | nudge | drag | drag | drag | drag | nudge | nudge |
| 0.05 | ×1 | drag | drag | drag | drag | drag | nudge | drag |
| 0.05 | ×2 | lift | lift | lift | lift | none | drag | drag |
| 0.05 | ×4 | lift | lift | lift | none | none | lift | drag |
| 0.1 | ×0.5 | nudge | drag | drag | drag | drag | nudge | nudge |
| 0.1 | ×1 | drag | drag | drag | drag | drag | nudge | drag |
| 0.1 | ×2 | lift | lift | lift | lift | none | nudge | drag |
| 0.1 | ×4 | lift | lift | lift | none | none | lift | drag |
| 0.2 | ×0.5 | nudge | drag | drag | drag | drag | nudge | nudge |
| 0.2 | ×1 | drag | drag | drag | drag | drag | nudge | drag |
| 0.2 | ×2 | lift | lift | lift | lift | none | nudge | drag |
| 0.2 | ×4 | lift | lift | lift | none | none | lift | drag |
| 0.4 | ×0.5 | nudge | drag | drag | drag | drag | nudge | drag |
| 0.4 | ×1 | drag | drag | drag | drag | drag | nudge | drag |
| 0.4 | ×2 | lift | lift | lift | lift | none | nudge | drag |
| 0.4 | ×4 | lift | lift | lift | none | none | lift | lift |
| 0.8 | ×0.5 | nudge | drag | drag | drag | drag | lift | drag |
| 0.8 | ×1 | drag | drag | drag | drag | drag | lift | drag |
| 0.8 | ×2 | lift | lift | lift | lift | none | lift | lift |
| 0.8 | ×4 | lift | lift | lift | none | none | lift | lift |
