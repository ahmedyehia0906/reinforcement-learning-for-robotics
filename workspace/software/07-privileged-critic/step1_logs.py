# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Plot training logs over the whole curriculum and compare the phase 4->5 and 5->6 boundaries.

    python step1_logs.py                 # Task 1 runs, writes results/v2/step1_*
    python step1_logs.py --v2            # fixed-trainer runs, writes results/v2/step3_*

Needs matplotlib and tensorboard.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import common

PHASE_STEPS = 4_000_000
ITER_STEPS = 8 * 2048
METRICS = ["losses/value_loss", "losses/explained_variance", "losses/approx_kl",
           "losses/clipfrac", "charts/episodic_return"]
SEEDS = [42, 43, 44]
COLORS = {"baseline": "tab:blue", "privileged": "tab:orange"}


def load(run_dir):
    """{metric: {phase: (steps within phase, values)}} from a run's per-phase TB logs."""
    data = {m: {} for m in METRICS}
    for phase in range(1, 8):
        matches = list((run_dir / "runs").glob(f"*-phase-{phase}__*"))
        assert len(matches) == 1, (run_dir, phase, matches)
        events = EventAccumulator(str(matches[0]), size_guidance={"scalars": 0})
        events.Reload()
        for metric in METRICS:
            scalars = events.Scalars(metric)
            data[metric][phase] = (np.array([s.step for s in scalars]),
                                   np.array([s.value for s in scalars]))
    return data


def window(series, start, stop):
    """Mean of the values logged in iterations [start, stop) of a phase."""
    steps, values = series
    mask = (steps > start * ITER_STEPS) & (steps <= stop * ITER_STEPS)
    return float(np.nanmean(values[mask])) if mask.any() else float("nan")


def plot(runs, path):
    fig, axes = plt.subplots(len(METRICS), len(SEEDS), figsize=(18, 14), sharex=True, sharey="row")
    for col, seed in enumerate(SEEDS):
        for row, metric in enumerate(METRICS):
            ax = axes[row][col]
            for variant in ("baseline", "privileged"):
                steps = np.concatenate([(p - 1) * PHASE_STEPS + runs[variant, seed][metric][p][0]
                                        for p in range(1, 8)])
                values = np.concatenate([runs[variant, seed][metric][p][1] for p in range(1, 8)])
                if metric == "charts/episodic_return":  # per episode: smooth over 50
                    kernel = np.ones(50) / 50
                    values, steps = np.convolve(values, kernel, "valid"), steps[49:]
                ax.plot(steps / 1e6, values, lw=0.8, alpha=0.85, color=COLORS[variant], label=variant)
            for phase in range(1, 7):
                ax.axvline(phase * PHASE_STEPS / 1e6, color="gray", lw=0.5)
            for phase in (5, 6):
                x = (phase - 1) * PHASE_STEPS / 1e6
                ax.axvspan(x, x + 0.6, color="gold", alpha=0.3)
            if metric in ("losses/value_loss", "losses/approx_kl"):
                ax.set_yscale("log")
            if metric == "losses/explained_variance":
                ax.set_ylim(-1, 1.05)
            if row == 0:
                ax.set_title(f"seed {seed}")
            if col == 0:
                ax.set_ylabel(metric.split("/")[1])
    axes[0][0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("environment steps (millions); yellow = start of phases 5 and 6")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def table(runs, path):
    lines = ["# Phase boundaries: last 10 iterations before vs first 10 after",
             "",
             "`episodic_return` is the mean over episodes that ended in those iterations.", ""]
    for boundary in (5, 6):
        lines += [f"## Phase {boundary - 1} -> {boundary}", "",
                  "| metric | seed | baseline before | baseline after | privileged before | privileged after |",
                  "|---|---|---|---|---|---|"]
        for metric in METRICS:
            for seed in SEEDS:
                cells = []
                for variant in ("baseline", "privileged"):
                    before_series = runs[variant, seed][metric][boundary - 1]
                    last = PHASE_STEPS // ITER_STEPS
                    cells.append(window(before_series, last - 10, last))
                    cells.append(window(runs[variant, seed][metric][boundary], 0, 10))
                lines.append(f"| {metric.split('/')[1]} | {seed} | " +
                             " | ".join(f"{c:.4g}" for c in cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()
    root = common.HERE / "runs" / "v2" if args.v2 else common.HERE / "runs"
    suffix = "_v2" if args.v2 else ""
    runs = {(v, s): load(root / f"{v}{suffix}_s{s}") for v in ("baseline", "privileged") for s in SEEDS}
    out = common.HERE / "results" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    name = "step3" if args.v2 else "step1"
    plot(runs, out / f"{name}_logs.png")
    table(runs, out / f"{name}_table.md")


if __name__ == "__main__":
    main()
