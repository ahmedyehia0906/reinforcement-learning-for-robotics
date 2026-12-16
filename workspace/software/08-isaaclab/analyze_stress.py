# SPDX-License-Identifier: Apache-2.0
"""Extended stress evaluation (lower gains, longer delays, bigger pushes): baseline against privileged. Usage:
    python analyze_stress.py results/mujoco_stress_e2.json e2 --out results/e4_stress_e2.md
"""
import argparse
from pathlib import Path

import numpy as np

from analysis_lib import compare, load, mmm

parser = argparse.ArgumentParser()
parser.add_argument("json"); parser.add_argument("prefix"); parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
meta, pol = load(args.json)


def feats(r):
    fall = np.array([[c["fall_rate"] for c in row] for row in r["grid"]])
    f = {"whole grid": fall.mean()}
    for i, g in enumerate(meta["gains"]):
        f[f"gain {g}"] = fall[i].mean()
    for i, d in enumerate(meta["delays"]):
        f[f"delay {d}"] = r["delay"][i]["fall_rate"]
    f["largest push survived"] = r["push_max"]
    f["drift (m)"] = float(np.mean([[c["drift"] for c in row] for row in r["grid"]]))
    return f


base = [feats(r) for n, r in pol.items() if n.startswith(f"{args.prefix}_baseline")]
priv = [feats(r) for n, r in pol.items() if n.startswith(f"{args.prefix}_privileged")]
lines = [f"Extended MuJoCo stress (same eval code, harder conditions: motor gains {meta['gains']}, delays {meta['delays']} steps, push impulses "
         f"{meta['push_impulses'][0]}-{meta['push_impulses'][-1]} N s). n = {len(base)} baseline, {len(priv)} privileged. Mean [min, max]; "
         "p = exact Mann-Whitney U (two-sided); delta = Cliff's delta (privileged vs baseline).", "",
         "| condition | baseline | privileged | diff (priv - base) [95% CI] | p | Cliff's delta |", "|---|---|---|---|---|---|"]
for k in base[0]:
    a = [m[k] for m in priv]; b = [m[k] for m in base]
    c = compare(a, b)
    lines.append(f"| {k} | {mmm(b)} | {mmm(a)} | {c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['p']:.3f} | {c['cliffs_delta']:+.2f} |")
args.out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
