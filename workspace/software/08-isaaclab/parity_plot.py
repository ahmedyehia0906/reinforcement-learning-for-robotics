# SPDX-License-Identifier: Apache-2.0
"""Overlay plots and RMS differences for the single-episode parity check (closed loop and open-loop replay)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
m = np.load(HERE / "results/parity_mujoco.npz")
i = np.load(HERE / "results/parity_isaac.npz")
t = np.arange(1, 2001) * 0.005
lines = ["| actor | signal | RMS MuJoCo | RMS Isaac | RMS of the difference (closed loop, 10 s) | open-loop difference, first 0.5 s | open-loop, first 1 s |", "|---|---|---|---|---|---|---|"]
fig, axes = plt.subplots(4, 2, figsize=(13, 9), sharex=True)
for c, name in enumerate(("deployed", "baseline_v2_s43")):
    sig = {"pitch (rad)": (m[f"{name}/obs"][:, 0], i[f"{name}/obs"][:, 0], i[f"{name}/open_obs"][:, 0]),
           "pitch rate (rad/s)": (m[f"{name}/obs"][:, 1], i[f"{name}/obs"][:, 1], i[f"{name}/open_obs"][:, 1]),
           "wheel velocity left (rad/s)": (m[f"{name}/obs"][:, 2], i[f"{name}/obs"][:, 2], i[f"{name}/open_obs"][:, 2]),
           "action left": (m[f"{name}/act"][:, 0], i[f"{name}/act"][:, 0], i[f"{name}/open_act"][:, 0])}
    for r, (lab, (a, b, o)) in enumerate(sig.items()):
        ax = axes[r, c]
        ax.plot(t, a, lw=0.8, label="MuJoCo"); ax.plot(t, b, lw=0.8, label="Isaac Lab"); ax.axvline(2.0, color="gray", ls=":", lw=0.8)
        ax.set_ylabel(lab, fontsize=8)
        if r == 0:
            ax.set_title(name + " (push at 2 s)")
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        lines.append(f"| {name} | {lab} | {rms(a):.4f} | {rms(b):.4f} | {rms(a - b):.4f} | {rms(a[:100] - o[:100]):.4f} | {rms(a[:200] - o[:200]):.4f} |")
axes[0, 0].legend(fontsize=8)
for ax in axes[-1]:
    ax.set_xlabel("time (s)")
fig.tight_layout()
fig.savefig(HERE / "results/parity_closed_loop.png", dpi=110)
(HERE / "results/parity_single_run.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
