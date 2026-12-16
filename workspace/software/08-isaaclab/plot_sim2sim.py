# SPDX-License-Identifier: Apache-2.0
"""Sim-to-sim figure: whole-grid fall rate of every policy in the MuJoCo evaluation and in the Isaac-side evaluation (same grid).
One small dot per seed, a line at the mean."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_lib import load, metrics

HERE = Path(__file__).resolve().parent
R = HERE / "results"
mj, iso = {}, {}
for f in (HERE.parent / "07-privileged-critic/results/v2/eval.json", R / "mujoco_eval_e2.json", R / "mujoco_eval_e5.json"):
    meta, pol = load(f)
    mj.update({n: metrics(r, meta)["grid"] for n, r in pol.items()})
for f in (R / "isaac_eval_seed1000_all.json", R / "isaac_eval_seed1000_e5.json"):
    for path, v in json.loads(f.read_text())["results"].items():
        p = Path(path.replace("\\", "/"))
        iso["deployed" if "balance_bot_fixes" in path else p.parent.name] = v["whole"]
groups = [("deployed (MuJoCo-trained)", ["deployed"])]
for pre, lab in (("baseline_s", "MuJoCo baseline"), ("privileged_s", "MuJoCo privileged"), ("baseline_v2_s", "MuJoCo baseline_v2"),
                 ("privileged_v2_s", "MuJoCo privileged_v2"), ("e2_baseline", "Isaac baseline, 28M"), ("e2_privileged", "Isaac privileged, 28M"),
                 ("e5_baseline", "Isaac baseline, 280M"), ("e5_privileged", "Isaac privileged, 280M")):
    names = sorted(n for n in mj if n.startswith(pre))
    groups.append((f"{lab} ({len(names)})", names))
fig, ax = plt.subplots(figsize=(9, 5))
for y, (lab, names) in enumerate(groups):
    for data, off, color in ((mj, -0.17, "#2a78d6"), (iso, 0.17, "#eb6834")):
        vals = [data[n] for n in names if n in data]
        if vals:
            ax.plot(vals, [y + off] * len(vals), "o", ms=5, color=color, alpha=0.6, mew=0)
            ax.plot([np.mean(vals)] * 2, [y + off - 0.15, y + off + 0.15], color=color, lw=2.5)
ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups], fontsize=9); ax.invert_yaxis()
ax.set_xlabel("fall rate over the whole grid (lower is better)"); ax.grid(True, axis="x", alpha=0.3)
ax.plot([], [], "o", color="#2a78d6", label="evaluated in MuJoCo"); ax.plot([], [], "o", color="#eb6834", label="evaluated in Isaac Lab")
ax.legend(loc="upper right", fontsize=9); ax.set_title("Sim-to-sim: the same policies in both simulators", fontsize=11)
fig.tight_layout(); fig.savefig(R / "sim2sim.png", dpi=140); print("ok")
