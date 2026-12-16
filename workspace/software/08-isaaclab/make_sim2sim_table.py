# SPDX-License-Identifier: Apache-2.0
"""One table with all policies on the existing MuJoCo evaluation (mean [min, max] over seeds), plus the Isaac-side vs MuJoCo gap
for the same actors. Reads the JSON results that exist; missing ones are skipped.

    python make_sim2sim_table.py
"""
import json
from pathlib import Path

import numpy as np

from analysis_lib import load, metrics, mmm

HERE = Path(__file__).resolve().parent
R = HERE / "results"
R07 = HERE.parent / "07-privileged-critic/results"

groups = {}   # name -> list of metric dicts
meta07, pol07 = load(R07 / "v2/eval.json")
for key, label in (("baseline_s", "MuJoCo-trained baseline (3 seeds)"), ("privileged_s", "MuJoCo-trained privileged (3 seeds)"),
                   ("baseline_v2_s", "MuJoCo-trained baseline_v2 (3 seeds)"), ("privileged_v2_s", "MuJoCo-trained privileged_v2 (3 seeds)")):
    groups[label] = [metrics(r, meta07) for n, r in pol07.items() if n.startswith(key)]
groups["deployed actor.h (1)"] = [metrics(pol07["deployed"], meta07)]
for tag, path, label in (("e2", R / "mujoco_eval_e2.json", "Isaac-trained, E2: 28M steps"), ("e5", R / "mujoco_eval_e5.json", "Isaac-trained, E5: 280M steps")):
    if path.exists():
        meta, pol = load(path)
        for variant in ("baseline", "privileged"):
            ms = [metrics(r, meta) for n, r in pol.items() if n.startswith(f"{tag}_{variant}")]
            if ms:
                groups[f"{label}, {variant} ({len(ms)} seeds)"] = ms

cols = [("grid", "falls, whole grid"), ("in", "falls, training range"), ("gain06", "falls, gain 0.6"), ("delay3", "falls, delay 3"),
        ("push", "push survived (N s)"), ("drift", "drift (m)"), ("action", "mean abs action")]
lines = ["| policies | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
for name, ms in groups.items():
    cells = []
    for k, _ in cols:
        vals = [m[k] for m in ms if k in m]
        cells.append(mmm(vals) if len(vals) > 1 else (f"{vals[0]:.3f}" if vals else "-"))
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
(R / "sim2sim_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# gap: Isaac-side evaluation (seed 1000) against MuJoCo evaluation for the same actors
iso_path = R / "isaac_eval_seed1000_all.json"
if iso_path.exists():
    iso = json.loads(iso_path.read_text())["results"]
    mj = {}
    for n, r in pol07.items():
        mj[n] = metrics(r, meta07)
    metaE, polE = load(R / "mujoco_eval_e2.json")
    for n, r in polE.items():
        mj[n] = metrics(r, metaE)
    rows = ["| actor | MuJoCo whole / in-range falls | Isaac whole / in-range falls | MuJoCo drift (m) | Isaac drift (m) |", "|---|---|---|---|---|"]
    for path, v in iso.items():
        p = Path(path)
        if "runs/isaac" in path.replace("\\", "/") or "isaac" in p.parts:
            name = p.parent.name
        elif "v2" in path:
            name = p.parent.name
        elif "balance_bot_fixes" in path:
            name = "deployed"
        else:
            name = p.parent.name
        if name not in mj:
            continue
        m = mj[name]
        rows.append(f"| {name} | {m['grid']:.3f} / {m['in']:.3f} | {v['whole']:.3f} / {v['in_range']:.3f} | {m['drift']:.3f} | {v['drift_m']:.3f} |")
    (R / "sim2sim_gap.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
