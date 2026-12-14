# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Plots and results/summary.md from results/eval.json and runs/*/phase*_charts.csv."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import common

RESULTS = common.HERE / "results"
VARIANTS = ["baseline", "privileged"]
COLORS = {"baseline": "tab:blue", "privileged": "tab:orange", "deployed": "tab:gray"}


def by_variant(policies):
    groups = {v: [r for n, r in policies.items() if n.startswith(v + "_")] for v in VARIANTS}
    return {v: g for v, g in groups.items() if g}


def grid_of(run, key):
    return np.array([[cell[key] for cell in row] for row in run["grid"]])


def heatmaps(meta, groups):
    means = {v: np.mean([grid_of(r, "fall_rate") for r in g], axis=0) for v, g in groups.items()}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = [("baseline: fall rate", means["baseline"], "Reds", 0, 1),
              ("privileged: fall rate", means["privileged"], "Reds", 0, 1),
              ("privileged - baseline", means["privileged"] - means["baseline"], "RdBu_r", -1, 1)]
    gains, masses = meta["gains"], meta["masses"]
    for ax, (title, data, cmap, vmin, vmax) in zip(axes, panels):
        image = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        ax.set(title=title, xlabel="mass scale", ylabel="motor gain")
        ax.set_xticks(range(len(masses)), masses)
        ax.set_yticks(range(len(gains)), gains)
        for (i, j), value in np.ndenumerate(data):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
        x0, x1 = masses.index(0.8), masses.index(1.2)
        y0, y1 = gains.index(0.6), gains.index(1.0)
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                               fill=False, lw=2.5, ec="black"))
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle("Fall rate, mean over seeds (black box = training range)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fall_rate_heatmaps.png", dpi=150)


def sweeps(meta, groups, policies):
    for filename, xs, getter, xlabel, ylabel in [
        ("delay_sweep.png", meta["delays"], lambda r: [c["fall_rate"] for c in r["delay"]],
         "action delay (5 ms steps)", "fall rate"),
        ("push_test.png", meta["push_impulses"], lambda r: r["push_survival"],
         "push impulse (N s)", "survival rate"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        lines = dict(groups)
        if "deployed" in policies:
            lines["deployed"] = [policies["deployed"]]
        for name, runs in lines.items():
            data = np.array([getter(r) for r in runs])
            ax.plot(xs, data.mean(0), marker="o", ms=3, label=name, color=COLORS[name])
            ax.fill_between(xs, data.min(0), data.max(0), alpha=0.2, color=COLORS[name])
        ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(-0.03, 1.03))
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / filename, dpi=150)


def learning_curves():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    phase_steps = 4_000_000
    grid = np.linspace(0, 7 * phase_steps, 700)
    for variant in VARIANTS:
        curves = []
        for run in sorted((common.HERE / "runs").glob(f"{variant}_s*")):
            if not (run / "DONE").exists():
                continue
            steps, returns = [], []
            for phase in range(1, 8):
                with open(run / f"phase{phase}_charts.csv") as f:
                    for row in csv.DictReader(f):
                        if row["episodic_return"]:
                            steps.append((phase - 1) * phase_steps + int(row["step"]))
                            returns.append(float(row["episodic_return"]))
            # Mean return of the episodes that ended in each bin
            edges = np.linspace(0, 7 * phase_steps, len(grid) + 1)
            index = np.digitize(steps, edges[1:-1])
            sums = np.bincount(index, returns, minlength=len(grid))
            counts = np.bincount(index, minlength=len(grid))
            filled = counts > 0
            curves.append(np.interp(grid, grid[filled], sums[filled] / counts[filled]))
        if curves:
            data = np.array(curves)
            ax.plot(grid, data.mean(0), label=variant, color=COLORS[variant], lw=1)
            ax.fill_between(grid, data.min(0), data.max(0), alpha=0.2, color=COLORS[variant])
    for phase in range(1, 8):
        ax.axvline((phase - 1) * phase_steps, color="gray", lw=0.5)
        ax.text((phase - 0.5) * phase_steps, 1.01, f"phase {phase}", ha="center",
                transform=ax.get_xaxis_transform(), fontsize=8)
    ax.set(xlabel="environment steps", ylabel="episodic return (mean, min/max over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curves.png", dpi=150)


def headline(meta, run):
    fall = grid_of(run, "fall_rate")
    inside = np.zeros_like(fall, dtype=bool)
    for i, gain in enumerate(meta["gains"]):
        for j, mass in enumerate(meta["masses"]):
            inside[i, j] = 0.6 <= gain <= 1.0 and 0.8 <= mass <= 1.2
    return {
        "fall rate, whole grid": fall.mean(),
        "fall rate, training range": fall[inside].mean(),
        "fall rate, outside training range": fall[~inside].mean(),
        "mean abs pitch (rad)": grid_of(run, "pitch").mean(),
        "final drift (m)": grid_of(run, "drift").mean(),
        "mean abs action": grid_of(run, "action").mean(),
        "fall rate, delay 2 steps": run["delay"][2]["fall_rate"],
        "fall rate, delay 3 steps": run["delay"][3]["fall_rate"],
        "largest push survived >=90% (N s)": run["push_max"],
    }


def summary(meta, groups, policies):
    columns = dict(groups)
    if "deployed" in policies:
        columns["deployed"] = [policies["deployed"]]
    values = {name: [headline(meta, r) for r in runs] for name, runs in columns.items()}
    lines = ["# Results", "", "Mean [min, max] over seeds.", "",
             "| metric | " + " | ".join(f"{n} (n={len(v)})" for n, v in values.items()) + " |",
             "|---|" + "---|" * len(values)]
    for metric in next(iter(values.values()))[0]:
        cells = []
        for runs in values.values():
            data = [r[metric] for r in runs]
            cells.append(f"{np.mean(data):.3f} [{min(data):.3f}, {max(data):.3f}]")
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    privileged = {n: grid_of(r, "fall_rate").mean() for n, r in policies.items()
                  if n.startswith("privileged_")}
    if privileged:
        best = min(privileged, key=privileged.get)
        lines += ["", f"Best privileged seed (lowest grid fall rate): `{best}` "
                      f"({privileged[best]:.3f})."]
        (RESULTS / "best_privileged.txt").write_text(best)
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    data = json.loads((RESULTS / "eval.json").read_text())
    meta, policies = data["meta"], data["policies"]
    groups = by_variant(policies)
    heatmaps(meta, groups)
    sweeps(meta, groups, policies)
    learning_curves()
    summary(meta, groups, policies)


if __name__ == "__main__":
    main()
