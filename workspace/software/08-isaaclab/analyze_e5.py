# SPDX-License-Identifier: Apache-2.0
"""E5: does 10x more training (280M steps) change robustness? Compares E5 against E2 per variant, on the unchanged MuJoCo evaluation and
on the extended stress evaluation, and baseline against privileged within E5.

    python analyze_e5.py --out results/e5_scale.md
"""
import argparse
from pathlib import Path

import numpy as np

from analysis_lib import compare, load, metrics, mmm

HERE = Path(__file__).resolve().parent
R = HERE / "results"
parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

meta2, p2 = load(R / "mujoco_eval_e2.json")
meta5, p5 = load(R / "mujoco_eval_e5.json")
s_meta2, s2 = load(R / "mujoco_stress_e2.json")
s_meta5, s5 = load(R / "mujoco_stress_e5.json")


def group(pol, meta, tag, variant):
    return [metrics(r, meta) for n, r in pol.items() if n.startswith(f"{tag}_{variant}")]


def stress_feats(r, meta):
    fall = np.array([[c["fall_rate"] for c in row] for row in r["grid"]])
    return {"stress whole grid": fall.mean(), "stress gain 0.2": fall[0].mean(), "stress gain 0.25": fall[1].mean(),
            "stress delay 6": r["delay"][meta["delays"].index(6)]["fall_rate"], "stress delay 8": r["delay"][meta["delays"].index(8)]["fall_rate"],
            "stress push (largest survived, 0 = below 0.04)": r["push_max"]}


lines = ["Mean [min, max] over seeds; p = exact Mann-Whitney U (two-sided), E5 against E2 of the same variant.", ""]
for variant in ("baseline", "privileged"):
    a = group(p5, meta5, "e5", variant); b = group(p2, meta2, "e2", variant)
    sa = [stress_feats(r, s_meta5) for n, r in s5.items() if n.startswith(f"e5_{variant}")]
    sb = [stress_feats(r, s_meta2) for n, r in s2.items() if n.startswith(f"e2_{variant}")]
    lines += [f"### {variant}: E5 (280M steps, n={len(a)}) against E2 (28M steps, n={len(b)})", "",
              "| metric | E2 (28M) | E5 (280M) | diff (E5 - E2) | p |", "|---|---|---|---|---|"]
    rows = [("falls, whole grid", [m["grid"] for m in b], [m["grid"] for m in a]), ("falls, training range", [m["in"] for m in b], [m["in"] for m in a]),
            ("falls, gain 0.4", [m["gain04"] for m in b], [m["gain04"] for m in a]), ("falls, delay 3", [m["delay3"] for m in b], [m["delay3"] for m in a]),
            ("largest push survived (N s)", [m["push"] for m in b], [m["push"] for m in a]), ("final drift (m)", [m["drift"] for m in b], [m["drift"] for m in a]),
            ("mean abs action", [m["action"] for m in b], [m["action"] for m in a])]
    for k in sa[0]:
        rows.append((k, [m[k] for m in sb], [m[k] for m in sa]))
    for label, x, y in rows:
        c = compare(y, x)
        lines.append(f"| {label} | {mmm(x)} | {mmm(y)} | {c['diff']:+.3f} | {c['p']:.3f} |")
    lines.append("")
ba = [metrics(r, meta5) for n, r in p5.items() if n.startswith("e5_baseline")]
pa = [metrics(r, meta5) for n, r in p5.items() if n.startswith("e5_privileged")]
lines += [f"### baseline against privileged within E5 (n={len(ba)} and {len(pa)})", "", "| metric | baseline | privileged | p |", "|---|---|---|---|"]
for k, label in (("grid", "falls, whole grid"), ("in", "falls, training range"), ("gain04", "falls, gain 0.4"), ("drift", "drift (m)"), ("action", "mean abs action"), ("push", "largest push survived")):
    c = compare([m[k] for m in pa], [m[k] for m in ba])
    lines.append(f"| {label} | {mmm([m[k] for m in ba])} | {mmm([m[k] for m in pa])} | {c['p']:.3f} |")
args.out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
