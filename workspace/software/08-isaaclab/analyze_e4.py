# SPDX-License-Identifier: Apache-2.0
"""E4 (and E5): baseline against privileged, N seeds each, on the MuJoCo evaluation. Usage:
    python analyze_e4.py results/mujoco_eval_e2.json e2 --out results/e4_stats_e2.md
"""
import argparse
import sys
from pathlib import Path

from analysis_lib import compare, load, metrics, mmm

parser = argparse.ArgumentParser()
parser.add_argument("json")
parser.add_argument("prefix")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
meta, pol = load(args.json)
base = {n: metrics(r, meta) for n, r in pol.items() if n.startswith(f"{args.prefix}_baseline")}
priv = {n: metrics(r, meta) for n, r in pol.items() if n.startswith(f"{args.prefix}_privileged")}
keys = [("grid", "falls, whole grid"), ("in", "falls, training range"), ("out", "falls, outside training range"),
        ("gain06", "falls, gain 0.6"), ("gain04", "falls, gain 0.4"), ("drift", "final drift (m)"), ("pitch", "mean abs pitch (rad)"),
        ("action", "mean abs action")]
if all("delay3" in m for m in list(base.values()) + list(priv.values())):
    keys += [("delay2", "falls, delay 2"), ("delay3", "falls, delay 3"), ("push", "largest push survived (N s)")]
lines = [f"n = {len(base)} baseline, {len(priv)} privileged runs. Mean [min, max]; p = exact two-sided Mann-Whitney U, "
         "delta = Cliff's delta (privileged vs baseline, + means privileged larger), CI = bootstrap 95% CI of the mean difference.", "",
         "| metric | baseline | privileged | diff (priv - base) [95% CI] | p | Cliff's delta |", "|---|---|---|---|---|---|"]
for k, label in keys:
    a = [m[k] for m in priv.values()]; b = [m[k] for m in base.values()]
    c = compare(a, b)
    lines.append(f"| {label} | {mmm(b)} | {mmm(a)} | {c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['p']:.3f} | {c['cliffs_delta']:+.2f} |")
args.out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
