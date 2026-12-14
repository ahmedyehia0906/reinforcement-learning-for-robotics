# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Summary figure from results/v2/eval.json: fall rates per seed and group. Needs matplotlib."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ("baseline", "privileged", "baseline_v2", "privileged_v2")

LABELS = ["baseline", "privileged critic", "baseline + fix", "privileged + fix", "current actor.h"]
PANELS = [("in", "training range"), ("gain06", "motor gain 0.6"), ("grid", "whole test grid")]


def main():
    data = json.loads((HERE / "results" / "v2" / "eval.json").read_text())
    gains, masses = np.array(data["meta"]["gains"]), np.array(data["meta"]["masses"])
    in_range = (gains[:, None] >= 0.6) & (masses[None, :] >= 0.8) & (masses[None, :] <= 1.2)
    scores = {}
    for name, r in data["policies"].items():
        fall = np.array([[c["fall_rate"] for c in row] for row in r["grid"]])
        scores[name] = {"grid": fall.mean(), "in": fall[in_range].mean(),
                        "gain06": fall[data["meta"]["gains"].index(0.6)].mean()}
    groups = [[scores[n] for n in scores if n.rsplit("_s", 1)[0] == g] for g in GROUPS]
    groups.append([scores["deployed"]])

    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        for y, group in enumerate(groups):
            values = [100 * s[key] for s in group]
            color = "#6b6b6b" if y == len(groups) - 1 else "#2a78d6"
            ax.plot(values, [y] * len(values), "o", ms=8, color=color, alpha=0.6, mec="white")
            ax.plot([np.mean(values)] * 2, [y - 0.3, y + 0.3], color=color, lw=2.5)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-4, 104 if key == "gain06" else 54)
        ax.set_xlabel("episodes fallen (%)")
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(left=False)
    axes[0].set_yticks(range(len(LABELS)), LABELS)
    axes[0].invert_yaxis()
    fig.suptitle("Falls, lower is better (dot = one seed, bar = mean)", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "v2" / "summary.png", dpi=140)


if __name__ == "__main__":
    main()
