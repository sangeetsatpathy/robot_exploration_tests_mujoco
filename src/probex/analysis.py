"""Summaries and plots from a results directory (trials.csv, probe_scores.csv, cells.csv, config.yaml).

Plots take an x-axis sweep key and an optional facet key, so they work for any sweep.
Numeric sweep values get a log axis when all positive; others are treated as categories.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

warnings.filterwarnings("ignore", message="An input array is constant")

TYPE_STYLE = {
    "direct": dict(color="#7f7f7f", marker="o"),
    "random_probe": dict(color="#bcbd22", marker="s"),
    "info_gain": dict(color="#1f77b4", marker="^"),
    "decision_info": dict(color="#9467bd", marker="D"),
    "task_aware": dict(color="#d62728", marker="v"),
    "oracle": dict(color="black", marker="", linestyle="--"),
}
VARIANT_LINES = ["-", ":", "-.", (0, (5, 1))]

# probe-score column -> strategy that maximises it
OBJECTIVES = {"eig_bits": "info_gain", "decision_bits": "decision_info",
              "task_value": "task value (ignores cost)", "net_gain": "task_aware"}


def short(key: str) -> str:
    return key.split(".")[-1]


def fmt(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)


def load(results_dir: str | Path):
    d = Path(results_dir)
    with open(d / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    return pd.read_csv(d / "trials.csv"), pd.read_csv(d / "probe_scores.csv"), pd.read_csv(d / "cells.csv"), cfg


def sweep_keys(cfg: dict) -> list[str]:
    return list((cfg.get("experiment", {}).get("sweep") or {}).keys())


def styles(trials: pd.DataFrame) -> dict:
    """Colour by strategy type; variants of the same type get different line styles."""
    out, seen = {}, {}
    for name, t in trials[["strategy", "strategy_type"]].drop_duplicates().itertuples(index=False):
        i = seen.get(t, 0)
        seen[t] = i + 1
        st = dict(TYPE_STYLE.get(t, {}))
        if i:
            st.update(linestyle=VARIANT_LINES[i % len(VARIANT_LINES)], markerfacecolor="white")
        out[name] = st
    return out


def _se(s: pd.Series) -> float:
    return s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan


def summarize(trials: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return trials.groupby(keys + ["strategy"]).agg(
        success=("success", "mean"), success_se=("success", _se),
        utility=("utility", "mean"), utility_se=("utility", _se),
        probe_rate=("n_probes", lambda s: (s > 0).mean()),
        cost=("cost", "mean"),
        p_true=("p_true_at_task", "mean"),
        entropy=("entropy_at_task", "mean"),
        top_probe=("probe", lambda s: s.mode().iloc[0]),
        n=("trial", "count"),
    ).reset_index()


def paired_diff(trials: pd.DataFrame, keys: list[str], a: str, b: str, col: str = "utility") -> pd.DataFrame:
    """Mean and SE of (a − b) per cell, paired by trial (same block, same noise)."""
    idx = keys + ["trial"]
    pa = trials[trials.strategy == a].set_index(idx)[col].astype(float)
    pb = trials[trials.strategy == b].set_index(idx)[col].astype(float)
    diff = (pa - pb).dropna().reset_index()
    g = diff.groupby(keys)[col] if keys else diff.groupby(lambda _: 0)[col]
    return g.agg(mean="mean", se=_se).reset_index()


def objective_picks(scores: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per cell: the probe each objective picks, and the net value it gives up compared with
    the best probe (net_regret_<objective> = max net_gain − net_gain of that pick)."""
    rows = []
    for kv, s in (scores.groupby(keys) if keys else [((), scores)]):
        kv = kv if isinstance(kv, tuple) else (kv,)
        row = dict(zip(keys, kv))
        best = s.net_gain.max()
        for col in OBJECTIVES:
            i = s[col].idxmax()
            row[f"pick_{col}"] = s.loc[i, "probe"]
            row[f"net_regret_{col}"] = best - s.loc[i, "net_gain"]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def _x(df: pd.DataFrame, x: str):
    try:
        return df[x].astype(float), None
    except (TypeError, ValueError):
        cats = sorted(df[x].unique(), key=str)
        return df[x].map({c: i for i, c in enumerate(cats)}), cats


def _facets(df, facet):
    return [(None, df)] if facet is None else [(v, df[df[facet] == v]) for v in sorted(df[facet].unique())]


def plot_metric(summary, st, x, facet, metric, out):
    facets = _facets(summary, facet)
    fig, axes = plt.subplots(1, len(facets), figsize=(3.6 * len(facets), 3.3), sharey=True, squeeze=False)
    try:
        logx = bool(np.all(summary[x].astype(float) > 0))
    except (TypeError, ValueError):
        logx = False
    for ax, (fv, sub) in zip(axes[0], facets):
        cats = None
        for strat, s in sub.groupby("strategy", sort=False):
            s = s.sort_values(x)
            xs, cats = _x(s, x)
            ax.errorbar(xs, s[metric], yerr=s.get(metric + "_se"), label=strat, capsize=2, **st.get(strat, {}))
        if cats is not None:
            ax.set_xticks(range(len(cats)), [fmt(c) for c in cats], rotation=30, fontsize=7)
        elif logx:
            ax.set_xscale("log")
        ax.set_xlabel(short(x))
        ax.set_title(f"{short(facet)}={fmt(fv)}" if facet else "", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(metric)
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_heatmap(df, x, y, val, out, title, cmap="RdBu", center=0.0):
    piv = df.pivot(index=y, columns=x, values=val).sort_index(ascending=False)
    v = piv.values.astype(float)
    span = np.nanmax(np.abs(v - center)) if np.isfinite(v).any() else 1.0
    span = span or 1.0
    fig, ax = plt.subplots(figsize=(1.1 * piv.shape[1] + 2, 0.7 * piv.shape[0] + 1.6))
    im = ax.imshow(v, cmap=cmap, vmin=center - span, vmax=center + span, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [fmt(c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [fmt(r) for r in piv.index])
    ax.set_xlabel(short(x))
    ax.set_ylabel(short(y))
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_probe_scores(scores, x, facet, out):
    """Info gain vs E[success] for every probe, one panel per cell. Labels = probe names;
    colour = expected cost. ▲ max info gain, ◆ max decision info, ○ max net value (task_aware)."""
    xs = sorted(scores[x].unique(), key=lambda v: (isinstance(v, str), v))
    fs = sorted(scores[facet].unique()) if facet else [None]
    fig, axes = plt.subplots(len(fs), len(xs), figsize=(2.7 * len(xs), 2.6 * len(fs)), squeeze=False,
                             constrained_layout=True)
    lo, hi = scores.exp_cost.min(), max(scores.exp_cost.max(), scores.exp_cost.min() + 1e-9)
    sc = None
    for r, fv in enumerate(fs):
        for c, xv in enumerate(xs):
            ax = axes[r][c]
            s = scores[(scores[x] == xv) & ((scores[facet] == fv) if facet else True)]
            sc = ax.scatter(s.eig_bits, s.task_value, c=s.exp_cost, cmap="viridis", vmin=lo, vmax=hi, s=18)
            for row in s.itertuples():
                ax.annotate(row.probe, (row.eig_bits, row.task_value), fontsize=5, xytext=(2, 2),
                            textcoords="offset points")
            for col, mk, size, colr, lab in [("eig_bits", "^", 80, "#1f77b4", "max info gain"),
                                             ("decision_bits", "D", 90, "#9467bd", "max decision info"),
                                             ("net_gain", "o", 130, "#d62728", "max net value")]:
                i = s[col].idxmax()
                ax.scatter(s.loc[i, "eig_bits"], s.loc[i, "task_value"], marker=mk, s=size, facecolor="none",
                           edgecolor=colr, lw=1.4, label=lab)
            ax.axhline(s.value_no_probe.iloc[0], color="gray", ls=":", lw=1)
            ax.set_title(f"{short(x)}={fmt(xv)}" + (f"\n{short(facet)}={fmt(fv)}" if facet else ""), fontsize=7)
            ax.tick_params(labelsize=6)
            if r == len(fs) - 1:
                ax.set_xlabel("expected info gain (bits)", fontsize=7)
            if c == 0:
                ax.set_ylabel("E[success] after probe", fontsize=7)
    axes[0][0].legend(fontsize=5, loc="lower right")
    if sc is not None and hi - lo > 1e-9:
        fig.colorbar(sc, ax=axes, shrink=0.6, label="expected cost")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_normalized(trials, cells, keys, out, a="task_aware", b="direct", color_by=None):
    if "task.target_width" not in keys or a not in set(trials.strategy) or b not in set(trials.strategy):
        return
    d = paired_diff(trials, keys, a, b, "success").merge(cells, on=keys)
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    groups = d.groupby(color_by) if color_by else [(None, d)]
    for v, s in groups:
        s = s.sort_values("width_over_spread")
        ax.errorbar(s.width_over_spread, s["mean"], yerr=s["se"], marker="o", capsize=2,
                    label=f"{short(color_by)}={fmt(v)}" if color_by else None)
    if color_by:
        ax.legend(fontsize=7)
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("target width / prior outcome spread")
    ax.set_ylabel(f"success({a}) − success({b})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def probe_choice(trials: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Fraction of trials in which each strategy ran each probe (per cell)."""
    t = trials.copy()
    g = t.groupby(keys + ["strategy", "probe"]).size().rename("n").reset_index()
    g["share"] = g["n"] / g.groupby(keys + ["strategy"])["n"].transform("sum")
    return g


def factor_effects(trials: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Main effects: mean utility / success of each strategy at each level of each sweep factor,
    averaged over all the other factors."""
    rows = []
    for k in keys:
        g = trials.groupby([k, "strategy"]).agg(utility=("utility", "mean"), success=("success", "mean"),
                                                 cost=("cost", "mean")).reset_index()
        g.insert(0, "factor", k)
        rows.append(g.rename(columns={k: "level"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def variant_effects(trials: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Each named variant vs its type's default (e.g. task_aware_map vs task_aware): paired utility
    difference overall and at each level of each sweep factor. This is how a strategy *setting*
    (controller, cost_weight, ...) interacts with the experiment's factors."""
    types = trials[["strategy", "strategy_type"]].drop_duplicates()
    names = set(trials.strategy)
    rows = []
    for v, t in types.itertuples(index=False):
        if v == t or t not in names:
            continue
        d = paired_diff(trials, keys, v, t)                    # per cell
        rows.append({"variant": v, "base": t, "factor": "(all)", "level": "", "mean_diff": d["mean"].mean()})
        for k in keys:
            for lvl, sub in d.groupby(k):
                rows.append({"variant": v, "base": t, "factor": k, "level": lvl, "mean_diff": sub["mean"].mean()})
    return pd.DataFrame(rows)


def plot_pick_maps(picks: pd.DataFrame, x: str, facet: str, out: Path, title: str = ""):
    """For each objective: which probe it picks in each (x, facet) cell (text), coloured by the net
    value it gives up compared with the best probe. Shows *where* an objective goes wrong."""
    cols = [c for c in OBJECTIVES if f"pick_{c}" in picks]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 0.55 * picks[facet].nunique() + 1.8),
                             squeeze=False)
    vmax = max(picks[[f"net_regret_{c}" for c in cols]].to_numpy().max(), 1e-6)
    for ax, c in zip(axes[0], cols):
        reg = picks.pivot(index=facet, columns=x, values=f"net_regret_{c}").sort_index(ascending=False)
        lab = picks.pivot(index=facet, columns=x, values=f"pick_{c}").reindex_like(reg)
        ax.imshow(reg.values.astype(float), cmap="Reds", vmin=0, vmax=vmax, aspect="auto")
        for i in range(reg.shape[0]):
            for j in range(reg.shape[1]):
                r = float(reg.values[i, j])
                ax.text(j, i, f"{lab.values[i, j]}\n{r:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if r > 0.6 * vmax else "black")
        ax.set_xticks(range(reg.shape[1]), [fmt(v) for v in reg.columns], fontsize=7)
        ax.set_yticks(range(reg.shape[0]), [fmt(v) for v in reg.index], fontsize=7)
        ax.set_xlabel(short(x), fontsize=8)
        ax.set_ylabel(short(facet), fontsize=8)
        ax.set_title(OBJECTIVES[c], fontsize=8)
    fig.suptitle((title + "  " if title else "") + "probe picked (net value lost vs best probe)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _slices(df: pd.DataFrame, extras: list[str]):
    """Yield (suffix, title, sub-frame) for every combination of the extra sweep keys."""
    if not extras:
        yield "", "", df
        return
    for vals, sub in df.groupby(extras):
        vals = vals if isinstance(vals, tuple) else (vals,)
        parts = [f"{short(k)}={fmt(v)}" for k, v in zip(extras, vals)]
        yield "__" + "__".join(parts), ", ".join(parts), sub


def make_all(results_dir: str | Path, x: str | None = None, facet: str | None = None) -> Path:
    """Tables for the whole experiment, and plots for each combination of the sweep keys beyond
    the first two (x and facet), e.g. utility__true_params=continuous.png."""
    trials, scores, cells, cfg = load(results_dir)
    keys = sweep_keys(cfg)
    x = x or (keys[0] if keys else None)
    if facet is None and len(keys) > 1:
        facet = [k for k in keys if k != x][0]
    extras = [k for k in keys if k not in (x, facet)]
    out = Path(results_dir) / "plots"
    out.mkdir(exist_ok=True)

    summ = summarize(trials, keys)
    summ.to_csv(out / "summary.csv", index=False)
    picks = objective_picks(scores, keys)
    picks.to_csv(out / "objective_picks.csv", index=False)
    probe_choice(trials, keys).to_csv(out / "probe_choice.csv", index=False)
    factor_effects(trials, keys).to_csv(out / "factor_effects.csv", index=False)
    variant_effects(trials, keys).to_csv(out / "variant_effects.csv", index=False)
    if x is None:
        print(summ.to_string())
        return out

    st = styles(trials)
    names = list(dict.fromkeys(trials.strategy))
    types = trials[["strategy", "strategy_type"]].drop_duplicates()
    pairs = [(a, b) for a, b in [("task_aware", "direct"), ("task_aware", "info_gain"),
                                 ("decision_info", "info_gain"), ("task_aware", "decision_info")]
             if a in names and b in names]
    pairs += [(n, t) for n, t in types.itertuples(index=False) if n != t and t in names]   # variant vs default

    for suf, title, s_sub in _slices(summ, extras):
        for metric in ["success", "utility", "probe_rate", "cost"]:
            plot_metric(s_sub, st, x, facet, metric, out / f"{metric}{suf}.png")
    for suf, title, sc_sub in _slices(scores, extras):
        plot_probe_scores(sc_sub, x, facet, out / f"probe_scores{suf}.png")
    if facet:
        for suf, title, p_sub in _slices(picks, extras):
            plot_pick_maps(p_sub, x, facet, out / f"pick_map{suf}.png", title)
        for suf, title, t_sub in _slices(trials, extras):
            for a, b in pairs:
                plot_heatmap(paired_diff(t_sub, [x, facet], a, b), x, facet, "mean",
                             out / f"heat_utility_{a}_minus_{b}{suf}.png",
                             f"utility: {a} − {b} (paired) {title}".strip())
            c_sub = cells if not extras else cells.merge(t_sub[extras].drop_duplicates(), on=extras)
            plot_normalized(t_sub, c_sub, [x, facet], out / f"gain_vs_normalized_width{suf}.png", color_by=facet)
    print(f"[plots] -> {out}")
    return out
