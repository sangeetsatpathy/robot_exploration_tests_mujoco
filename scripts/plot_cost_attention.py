"""Figures and tables for the cost_attention experiment (real trial outcomes, on-grid).

    python scripts/plot_cost_attention.py            # reads results/cost_attention, writes .../plots/figures/

1. fig1_two_by_two.png      mean utility: ignores cost vs counts cost, for each picker
2. fig2_utility_vs_lambda.png  mean utility as the cost weight grows; task_aware as reference lines
3. fig3_best_lambda.png     which cost weight is best in each setting (no single value works)
4. fig4_success_vs_cost.png success vs cost paid in four settings, with lines of equal utility
5. fig5_gap_heatmap.png     task_aware minus the best single-λ info picker, per setting
6. tables.md                the numbers behind them + which probe each variant ran
"""
import argparse, re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/cost_attention")
args = ap.parse_args()
res = Path(args.results)
out = res / "plots" / "figures"
out.mkdir(parents=True, exist_ok=True)

t = pd.read_csv(res / "trials.csv")
K = ["task.target_width", "sensing.noise_scale"]
cell = t.groupby(K + ["strategy"]).agg(success=("success", "mean"), cost=("cost", "mean"),
                                       utility=("utility", "mean"),
                                       probe=("probe", lambda s: s.mode().iloc[0])).reset_index()
U = cell.pivot_table(index=K, columns="strategy", values="utility")


def lam(name):                       # info_gain_c5 -> 5 ; info_gain -> 0
    m = re.search(r"_c(\d+)$", name)
    return int(m.group(1)) if m else 0


fams = {"info_gain": sorted([c for c in U if c.startswith("info_gain")], key=lam),
        "decision_info": sorted([c for c in U if c.startswith("decision_info")], key=lam)}
GREY, BLUE, PURPLE, ORANGE = "#888780", "#257de0", "#7f77dd", "#f47230"
widths, noises = sorted(t[K[0]].unique()), sorted(t[K[1]].unique())

# ---------------------------------------------------------------- fig 1: the 2x2
best_single = {f: max([c for c in cols if lam(c) > 0], key=lambda c: U[c].mean()) for f, cols in fams.items()}  # counts cost
rows = [("info_gain", U["info_gain"].mean(), U[best_single["info_gain"]].mean(), U[fams["info_gain"]].max(axis=1).mean()),
        ("decision_info", U["decision_info"].mean(), U[best_single["decision_info"]].mean(),
         U[fams["decision_info"]].max(axis=1).mean()),
        ("task_aware", U["task_aware_nocost"].mean(), U["task_aware"].mean(), np.nan)]
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(3)
ax.bar(x - 0.2, [r[1] for r in rows], 0.36, color="#d3d1c7", label="ignores cost")
ax.bar(x + 0.2, [r[2] for r in rows], 0.36, color=[GREY, GREY, BLUE], label="counts cost (best single λ; task_aware λ = 1)")
for i, r in enumerate(rows):
    ax.text(i - 0.2, r[1] + 0.003, f"{r[1]:.3f}", ha="center", fontsize=9)
    ax.text(i + 0.2, r[2] + 0.003, f"{r[2]:.3f}", ha="center", fontsize=9, fontweight="bold" if i == 2 else None)
    if not np.isnan(r[3]):
        ax.plot([i + 0.02, i + 0.38], [r[3], r[3]], color="k", ls=":", lw=1)
        ax.text(i + 0.4, r[3], f"λ re-tuned per\nsetting: {r[3]:.3f}", fontsize=7, va="center")
ax.set_xticks(x, [r[0] for r in rows])
ax.set_ylim(0.48, 0.57)
ax.set_ylabel("mean utility over 20 settings")
ax.set_title("Counting cost only pays off when benefit is in success units", fontsize=11)
ax.legend(fontsize=8, loc="upper left", frameon=False)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "fig1_two_by_two.png", dpi=160); plt.close(fig)

# ---------------------------------------------------------------- fig 2: utility vs lambda
fig, ax = plt.subplots(figsize=(7.5, 4))
for f, c, mk in [("info_gain", GREY, "o"), ("decision_info", PURPLE, "D")]:
    ls = [lam(n) for n in fams[f]]
    ax.plot(ls, [U[n].mean() for n in fams[f]], marker=mk, color=c, label=f)
ax.axhline(U["task_aware"].mean(), color=BLUE, lw=2, label="task_aware (λ = 1)")
ax.axhline(U["task_aware_nocost"].mean(), color=BLUE, lw=1.2, ls="--", label="task_aware, cost-blind")
ax.axhline(U["direct"].mean(), color="#b4b2a9", lw=1, ls=":", label="direct (no probe)")
ax.set_xscale("symlog", linthresh=2)
ax.set_xticks([0, 2, 5, 10, 20], ["0\n(ignores cost)", "2", "5", "10", "20"])
ax.set_xlabel("cost weight λ for the information pickers (bits per unit cost)")
ax.set_ylabel("mean utility over 20 settings")
ax.set_title("No cost weight lets information gain catch task_aware", fontsize=11)
ax.legend(fontsize=8, frameon=False, loc="lower left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "fig2_utility_vs_lambda.png", dpi=160); plt.close(fig)

# ---------------------------------------------------------------- fig 3: best lambda per setting
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, f in zip(axes, fams):
    best = U[fams[f]].idxmax(axis=1).map(lam).unstack(K[0]).sort_index(ascending=False)
    gain = (U[fams[f]].max(axis=1) - U[f]).unstack(K[0]).sort_index(ascending=False)
    tie = gain.values < 0.005                    # best λ no better than ignoring cost: not a real preference
    shade = np.where(tie, 0, np.log2(best.values + 1))
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=np.log2(21), aspect="auto")
    for i in range(best.shape[0]):
        for j in range(best.shape[1]):
            txt = "no gain\nfrom cost" if tie[i, j] else f"λ={best.values[i, j]}\n+{gain.values[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if (not tie[i, j] and best.values[i, j] >= 10) else "black")
    ax.set_xticks(range(len(widths)), [f"{w:g}" for w in widths]); ax.set_xlabel("target width (m)")
    ax.set_yticks(range(len(noises)), [f"×{n:g}" for n in sorted(noises, reverse=True)]); ax.set_ylabel("probe noise")
    ax.set_title(f"{f}: best cost weight per setting\n(+ = utility gained over ignoring cost)", fontsize=9)
fig.suptitle("The best cost weight changes with the setting: bits have no fixed price", fontsize=11)
fig.tight_layout(); fig.savefig(out / "fig3_best_lambda.png", dpi=160); plt.close(fig)

# ---------------------------------------------------------------- fig 4: success vs cost
show = ["direct", "info_gain", "info_gain_c5", "task_aware_nocost", "task_aware"]
sty = {"direct": ("#b4b2a9", "s"), "info_gain": (GREY, "o"), "info_gain_c5": (GREY, "^"),
       "decision_info": (PURPLE, "D"), "decision_info_c5": (PURPLE, "v"),
       "task_aware_nocost": (BLUE, "P"), "task_aware": (BLUE, "*")}
picks = [(0.1, 0.5), (0.1, 2.0), (0.8, 0.5), (0.4, 2.0)]
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
axes = axes.ravel()
for ax, (w, n) in zip(axes, picks):
    sub = cell[(cell[K[0]] == w) & (cell[K[1]] == n) & cell.strategy.isin(show)]
    lo, hi = sub.success.min() - 0.05, sub.success.max() + 0.05
    cs = np.linspace(0, 0.16, 50)
    for u in np.arange(-0.2, 1.01, 0.05):        # lines of equal utility: success = u + cost
        ax.plot(cs, u + cs, color="#e7e7e7", lw=0.8, zorder=0)
    for r in sub.itertuples():
        c, mk = sty[r.strategy]
        ax.scatter(r.cost, r.success, color=c, marker=mk, s=120 if r.strategy == "task_aware" else 60, zorder=3,
                   edgecolor="k" if r.strategy == "task_aware" else None)
    # one label per distinct point: strategies that made the same choice share it
    sub = sub.assign(px=sub.cost.round(3), py=sub.success.round(2))
    for k, ((px, py), grp) in enumerate(sub.groupby(["px", "py"])):
        names = ", ".join(grp.strategy)
        ax.annotate(f"{names}\n({grp.probe.iloc[0]})", (px, py), xytext=(6, 8 if k % 2 else -22),
                    textcoords="offset points", fontsize=7)
    ax.set_xlim(-0.01, 0.22); ax.set_ylim(lo, hi)
    ax.set_xlabel("average cost paid"); ax.set_ylabel("success")
    ax.set_title(f"width {w:g} m, noise ×{n:g}", fontsize=9)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.suptitle("Success vs cost paid (probe run in brackets); grey lines = equal utility, up-left is better\n"
             "info_gain_c5 = info_gain with cost weight 5", fontsize=11)
fig.tight_layout(); fig.savefig(out / "fig4_success_vs_cost.png", dpi=160); plt.close(fig)

# ---------------------------------------------------------------- fig 5: gap heatmap
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, f in zip(axes, fams):
    gap = (U["task_aware"] - U[best_single[f]]).unstack(K[0]).sort_index(ascending=False)
    v = np.abs(gap.values).max()
    ax.imshow(gap.values, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
    for i in range(gap.shape[0]):
        for j in range(gap.shape[1]):
            ax.text(j, i, f"{gap.values[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(widths)), [f"{w:g}" for w in widths]); ax.set_xlabel("target width (m)")
    ax.set_yticks(range(len(noises)), [f"×{n:g}" for n in sorted(noises, reverse=True)]); ax.set_ylabel("probe noise")
    ax.set_title(f"task_aware − {best_single[f]} (best single λ)", fontsize=9)
fig.suptitle("Where task_aware beats a cost-weighted information picker (blue = task_aware better)", fontsize=11)
fig.tight_layout(); fig.savefig(out / "fig5_gap_heatmap.png", dpi=160); plt.close(fig)

# ---------------------------------------------------------------- tables
lines = ["# cost_attention tables (real outcomes, on-grid, 300 trials per setting)\n",
         "## Mean utility over 20 settings\n", "| picker | ignores cost | counts cost, best single λ > 0 | any λ, re-tuned per setting |",
         "| --- | --- | --- | --- |"]
for r in rows:
    lines.append(f"| {r[0]} | {r[1]:.3f} | {r[2]:.3f} | {'' if np.isnan(r[3]) else f'{r[3]:.3f}'} |")
lines += ["\n## Mean utility by cost weight\n", "| strategy | λ | mean utility | mean success | mean cost |",
          "| --- | --- | --- | --- | --- |"]
agg = cell.groupby("strategy")[["utility", "success", "cost"]].mean()
for f in fams:
    for n in fams[f]:
        lines.append(f"| {f} | {lam(n)} | {agg.loc[n, 'utility']:.3f} | {agg.loc[n, 'success']:.3f} | {agg.loc[n, 'cost']:.3f} |")
for n, l in [("task_aware_nocost", 0), ("task_aware", 1)]:
    lines.append(f"| task_aware | {l} | {agg.loc[n, 'utility']:.3f} | {agg.loc[n, 'success']:.3f} | {agg.loc[n, 'cost']:.3f} |")
lines += ["\n## Probe run by each variant (most common), per setting\n"]
P = cell.pivot_table(index=K, columns="strategy", values="probe", aggfunc="first")
cols = fams["info_gain"] + ["task_aware_nocost", "task_aware"]
lines.append("| width | noise | " + " | ".join(cols) + " |")
lines.append("| --- | --- | " + " | ".join(["---"] * len(cols)) + " |")
for (w, n), r in P.iterrows():
    lines.append(f"| {w:g} | ×{n:g} | " + " | ".join(str(r[c]) for c in cols) + " |")
(out / "tables.md").write_text("\n".join(lines) + "\n")
print(f"[cost_attention] figures + tables -> {out}")
