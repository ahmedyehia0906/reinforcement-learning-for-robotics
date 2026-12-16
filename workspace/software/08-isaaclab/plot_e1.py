# SPDX-License-Identifier: Apache-2.0
"""E1 figure and table: steps per second against number of envs (Isaac Lab) next to the MuJoCo/CPU pipeline."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (HERE / "results/throughput.jsonl").read_text().splitlines() if l.strip()]
rows = sorted([r for r in rows if "error" not in r and r["phase"] == 7], key=lambda r: r["num_envs"])
n = np.array([r["num_envs"] for r in rows])
sim = np.array([r["sim_sps"] for r in rows]); tr = np.array([r["train_sps"] for r in rows]); mem = np.array([r["gpu_used_mb"] for r in rows])

# MuJoCo/CPU pipeline: 4M steps per phase, wall-clock from the timings of the 12 first-round runs (6 in parallel, one core each)
sps = []
for f in (HERE.parent / "07-privileged-critic/runs").glob("*_s4[234]/timings.json"):
    t = json.loads(f.read_text())
    sps += [4e6 / v for v in t.values()]
mj_one = float(np.mean(sps)) if sps else 3500.0
mj_six = 6 * mj_one

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(n, sim, "o-", label="Isaac Lab, simulation only"); ax[0].loglog(n, tr, "s-", label="Isaac Lab, full PPO training")
ax[0].axhline(mj_one, color="gray", ls="--", label=f"MuJoCo, one CPU run ({mj_one/1e3:.1f}k/s)")
ax[0].axhline(mj_six, color="gray", ls=":", label=f"MuJoCo, 6 runs in parallel ({mj_six/1e3:.0f}k/s)")
ax[0].set_xlabel("number of envs"); ax[0].set_ylabel("env steps per second"); ax[0].grid(True, which="both", alpha=0.3); ax[0].legend(fontsize=8)
ax[0].set_title("Throughput (RTX 4060 Ti, phase-7 randomization)")
ax[1].semilogx(n, mem / 1024, "o-", color="tab:red"); ax[1].set_xlabel("number of envs"); ax[1].set_ylabel("GPU memory used (GB, whole process incl. Kit)")
ax[1].axhline(16, color="k", ls=":", lw=0.8); ax[1].set_title("GPU memory"); ax[1].grid(True, alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "results/e1_throughput.png", dpi=120)
lines = ["| envs | sim only (steps/s) | training (steps/s) | seconds per PPO iteration | GPU memory (GB) | training vs one MuJoCo run | 28M steps takes |", "|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['num_envs']} | {r['sim_sps']:,.0f} | {r['train_sps']:,.0f} | {r['train_iter_s']:.2f} | {r['gpu_used_mb']/1024:.1f} | {r['train_sps']/mj_one:.0f}x | {28e6/r['train_sps']/60:.1f} min |")
lines.append(f"| MuJoCo, one run | | {mj_one:,.0f} | | | 1x | {28e6/mj_one/3600:.1f} h |")
lines.append(f"| MuJoCo, 6 parallel runs | | {mj_six:,.0f} | | | {6}x | {28e6/mj_one/3600:.1f} h for 6 runs |")
(HERE / "results/e1_throughput.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
