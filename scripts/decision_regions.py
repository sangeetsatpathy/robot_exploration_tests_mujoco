"""Where in (mass, friction) space does a given push succeed? Uses the analytic slide distance
(matches MuJoCo to ~1%):  d = (F/m)(F/m - mu g) T^2 / (2 mu g).

    python scripts/decision_regions.py --width 0.2
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from probex.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=float, default=0.2)
ap.add_argument("--target", type=float, default=1.0)
ap.add_argument("--out", default="results/sanity/decision_regions.png")
args = ap.parse_args()
g = 9.81
cfg = load_config()
gm, gmu = np.array(cfg["physics"]["masses"]), np.array(cfg["physics"]["frictions"])
lo, hi = args.target - args.width / 2, args.target + args.width / 2

def dist(m, mu, F, T):
    a = F / m - mu * g
    return np.where(a > 0, (F / m) * a * T**2 / (2 * mu * g), 0.0)

def force_for(m, mu, d, T):            # force that stops the block exactly at d
    return m * (mu * g + np.sqrt((mu * g) ** 2 + 8 * mu * g * d / T**2)) / 2

M, MU = np.meshgrid(np.linspace(0.7, 1.35, 400), np.linspace(0.17, 0.33, 400))
T = 0.05
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# left: success bands of a few pushes (each aimed at the centre for one grid model)
ax = axes[0]
aims = [(0.8, 0.2), (1.0, 0.25), (1.25, 0.3), (1.0, 0.2), (1.25, 0.25)]
cols = plt.cm.tab10(np.arange(len(aims)))
for (m0, mu0), c in zip(aims, cols):
    F = force_for(m0, mu0, args.target, T)
    ok = (dist(M, MU, F, T) >= lo) & (dist(M, MU, F, T) <= hi)
    ax.contourf(M, MU, ok.astype(float), levels=[0.5, 1.5], colors=[c], alpha=0.35)
    ax.contour(M, MU, ok.astype(float), levels=[0.5], colors=[c], linewidths=1)
    ax.plot([], [], color=c, lw=6, alpha=0.5, label=f"F={F:.1f} N, T={T}s (aimed at m={m0}, μ={mu0})")
GM, GMU = np.meshgrid(gm, gmu)
ax.scatter(GM, GMU, c="k", s=30, zorder=5, label="9 candidate models")
ax.set_xlabel("mass m (kg)"); ax.set_ylabel("friction μ")
ax.set_title(f"Where each push succeeds (target {lo:.2f}–{hi:.2f} m)", fontsize=10)
ax.legend(fontsize=7, loc="upper right")

# right: force needed to land at the centre, with iso-lines of m^2 mu
ax = axes[1]
Fc = force_for(M, MU, args.target, T)
cs = ax.contourf(M, MU, Fc, levels=20, cmap="viridis")
fig.colorbar(cs, ax=ax, label=f"force to land at {args.target} m with T={T}s (N)")
iso = ax.contour(M, MU, M**2 * MU, levels=np.round(np.unique(GM**2 * GMU), 3), colors="w", linewidths=0.6)
ax.clabel(iso, fontsize=6, fmt="m²μ=%.2f")
ax.scatter(GM, GMU, c="r", s=30, zorder=5)
for m0, mu0 in zip(GM.ravel(), GMU.ravel()):
    ax.annotate(f"{force_for(m0, mu0, args.target, T):.0f}N", (m0, mu0), xytext=(4, 4), textcoords="offset points",
                fontsize=7, color="w")
ax.set_xlabel("mass m (kg)"); ax.set_ylabel("friction μ")
ax.set_title("Required force: constant along curves of m²μ (white)", fontsize=10)
fig.tight_layout()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=150)
print("saved", args.out)

# numbers: force interval for the middle model, and which grid models each push covers
for T_ in [0.05, 0.1, 0.2]:
    print(f"m=1, mu=0.25, T={T_}: force must be in [{force_for(1, 0.25, lo, T_):.2f}, {force_for(1, 0.25, hi, T_):.2f}] N")
for (m0, mu0) in aims:
    F = force_for(m0, mu0, args.target, T)
    cov = [(m, u) for m in gm for u in gmu if lo <= dist(m, u, F, T) <= hi]
    print(f"push aimed at ({m0},{mu0}): F={F:.1f} covers {cov}")
