"""Physics sanity check and a look at how different the 9 candidate models are.

1. MuJoCo slide distance vs the analytic formula d = (F/m)(F/m − mu g) T² / (2 mu g).
2. Plot: final distance vs impulse for each model (from the prediction table).

    python scripts/sanity_check.py
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from probex.config import load_config
from probex.env import BlockSlideSim, analytic_distance
from probex.models import build_table

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--out", default="results/sanity")
args = ap.parse_args()
cfg = load_config(args.config, args.set)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
sim = BlockSlideSim(cfg["physics"])
table = build_table(cfg, sim)
M = table.models

print("mass  mu    F     T     mujoco   analytic  rel.err")
worst = 0.0
for k in range(len(M)):
    for F, T in [(5, 0.1), (20, 0.05), (8, 0.3)]:
        d_sim = sim.push(M.masses[k], M.frictions[k], F, T)
        d_ana = analytic_distance(M.masses[k], M.frictions[k], F, T, cfg["physics"]["gravity"])
        rel = abs(d_sim - d_ana) / max(d_ana, 1e-6)
        worst = max(worst, rel if d_ana > 1e-3 else 0)
        print(f"{M.masses[k]:<5g} {M.frictions[k]:<5g} {F:<5g} {T:<5g} {d_sim:8.4f} {d_ana:9.4f}  {rel:7.2%}")
print(f"worst relative error (d > 1 mm): {worst:.3%}")

p = table.pushes
nT, nF = p.grid_shape
fig, axes = plt.subplots(1, nT, figsize=(4 * nT, 3.3), squeeze=False)
for i in range(nT):
    ax, sl = axes[0][i], slice(i * nF, (i + 1) * nF)
    for k in range(len(M)):
        ax.plot(p.forces[sl] * p.durations[sl], table.final[sl, k],
                label=f"{M.label(k)} (m²μ={M.masses[k]**2 * M.frictions[k]:.3f})")
    tgt, w = cfg["task"]["target"], cfg["task"]["target_width"]
    ax.axhspan(tgt - w / 2, tgt + w / 2, color="green", alpha=0.15)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.05, 20)
    ax.set_xlabel("impulse F·T (N·s)"); ax.set_ylabel("final distance (m)")
    ax.set_title(f"task pushes, T={p.durations[i * nF]:g}s", fontsize=9); ax.grid(alpha=0.3)
axes[0][-1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(out / "distance_vs_impulse.png", dpi=150); plt.close(fig)
print(f"[sanity] plot -> {out}")
