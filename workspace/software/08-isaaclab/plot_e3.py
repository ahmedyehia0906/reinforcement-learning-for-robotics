# SPDX-License-Identifier: Apache-2.0
"""E3: quality (MuJoCo evaluation) against wall-clock time for the MuJoCo/CPU pipeline and for Isaac Lab, at phase ends 4-7,
and time to solution ("solved" = falls in the training range <= 0.02 and whole-grid falls <= the first-round MuJoCo baseline
mean, 0.260)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_lib import load, metrics

HERE = Path(__file__).resolve().parent
R07 = HERE.parent / "07-privileged-critic"
SOLVED_IN, SOLVED_GRID = 0.02, 0.260

meta, mj = load(HERE / "results/e3_mujoco_phase_ckpts.json")
meta2, iso = load(HERE / "results/e3_mujoco_isaac_phase_ckpts.json")


def mj_times(variant, seed):
    t = json.loads((R07 / f"runs/{variant}_s{seed}/timings.json").read_text())
    cum, out = 0.0, {}
    for p in range(1, 8):
        cum += t[str(p)]; out[p] = cum
    return out


def iso_times(variant, seed):
    rows = list(csv.DictReader(open(HERE / f"runs/isaac/e2_{variant}_s{seed}/progress.csv")))
    out = {}
    for r in rows:
        out[int(r["phase"])] = float(r["wall_s"])
    return out


series = []   # (label, family, variant, seed, [(t_s, grid, in)])
for name, r in mj.items():
    _, variant, s, p = name.split("_")
    series.append((variant, "MuJoCo / CPU (6 runs in parallel)", int(s[1:]), int(p[1:]), mj_times(variant, int(s[1:]))[int(p[1:])], metrics(r, meta)))
for name, r in iso.items():
    _, variant, s, p = name.split("_")
    series.append((variant, "Isaac Lab (32768 envs)", int(s[1:]), int(p[1:]), iso_times(variant, int(s[1:]))[int(p[1:])], metrics(r, meta2)))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharex=True)
colors = {"MuJoCo / CPU (6 runs in parallel)": "tab:gray", "Isaac Lab (32768 envs)": "tab:blue"}
for ax, key, lab in ((axes[0], "in", "falls, training range"), (axes[1], "grid", "falls, whole grid")):
    for family, c in colors.items():
        for variant, ls in (("baseline", "-"), ("privileged", "--")):
            runs = sorted({(s) for v, f, s, p, t, m in series if f == family and v == variant})
            for s in runs:
                pts = sorted([(t, m[key]) for v, f, ss, p, t, m in series if f == family and v == variant and ss == s])
                ax.plot([x / 60 for x, _ in pts], [y for _, y in pts], ls, color=c, marker="o", ms=3, lw=0.9, alpha=0.8)
    ax.set_xscale("log"); ax.set_xlabel("wall-clock minutes at the end of phase 4, 5, 6, 7"); ax.set_ylabel(lab); ax.grid(True, which="both", alpha=0.3)
axes[0].axhline(SOLVED_IN, color="g", ls=":"); axes[1].axhline(SOLVED_GRID, color="g", ls=":")
axes[0].plot([], [], color="tab:gray", label="MuJoCo / CPU"); axes[0].plot([], [], color="tab:blue", label="Isaac Lab, 32768 envs")
axes[0].plot([], [], "k-", label="baseline"); axes[0].plot([], [], "k--", label="privileged"); axes[0].legend(fontsize=8)
fig.suptitle("Quality (existing MuJoCo evaluation) against wall-clock time; green line = 'solved' threshold")
fig.tight_layout(); fig.savefig(HERE / "results/e3_time_to_solution.png", dpi=120)

lines = ["| pipeline | variant | seed | first phase end that is 'solved' | wall-clock at that point | final (phase 7) in-range / whole-grid falls |", "|---|---|---|---|---|---|"]
for family in colors:
    for variant in ("baseline", "privileged"):
        for s in sorted({ss for v, f, ss, p, t, m in series if f == family and v == variant}):
            pts = sorted([(p, t, m) for v, f, ss, p, t, m in series if f == family and v == variant and ss == s])
            solved = [(p, t) for p, t, m in pts if m["in"] <= SOLVED_IN and m["grid"] <= SOLVED_GRID]
            last = pts[-1][2]
            lines.append(f"| {family} | {variant} | {s} | {('phase %d' % solved[0][0]) if solved else 'not within the 28M-step budget'} | "
                         f"{(('%.1f min' % (solved[0][1] / 60))) if solved else '-'} | {last['in']:.3f} / {last['grid']:.3f} |")
(HERE / "results/e3_time_to_solution.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
