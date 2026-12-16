# SPDX-License-Identifier: Apache-2.0
"""Training curves of the E2 and E5 runs from progress.csv: mean action std and fraction of finished episodes that ended in a fall,
against environment steps (phase boundaries marked)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for prefix, color in (("e2", "tab:blue"), ("e5", "tab:red")):
    for d in sorted((HERE / "runs/isaac").glob(f"{prefix}_*")):
        f = d / "progress.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f)))
        steps = [float(r["env_steps"]) for r in rows]
        ls = "-" if "baseline" in d.name else "--"
        ax[0].plot(steps, [float(r["action_std"]) for r in rows], ls, color=color, lw=0.8, alpha=0.7)
        ax[1].plot(steps, [float(r["fall_fraction"]) if int(r["episodes"]) > 20 else float("nan") for r in rows], ls, color=color, lw=0.8, alpha=0.7)
for a, t in zip(ax, ("mean action std (exploration noise)", "fraction of finished episodes that ended in a fall (> 20 episodes in the window)")):
    a.set_xscale("log"); a.set_xlabel("environment steps"); a.set_title(t, fontsize=9); a.grid(True, which="both", alpha=0.3)
ax[0].set_yscale("log")
ax[0].plot([], [], color="tab:blue", label="E2, 28M steps"); ax[0].plot([], [], color="tab:red", label="E5, 280M steps"); ax[0].plot([], [], "k-", label="baseline"); ax[0].plot([], [], "k--", label="privileged"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "results/training_curves.png", dpi=120)
print("ok")
