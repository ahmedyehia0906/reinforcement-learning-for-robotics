# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Pool the 12 trained policies (3 seeds x 2 variants x 2 trainers) and compare privileged against baseline with an
exact two-sided permutation test on the rank-sum (Mann-Whitney U), for the in-range fall rate and the gain-0.6 fall
rate. Reads results/v2/eval.json, writes results/v2/pooled_rank_tests.md.

    python pooled_rank_test.py
"""
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ev = json.loads((HERE / "results/v2/eval.json").read_text())
gains, masses = ev["meta"]["gains"], ev["meta"]["masses"]


def metrics(p):
    fall = np.array([[c["fall_rate"] for c in row] for row in p["grid"]])  # [gain, mass]
    g = np.array(gains)[:, None]
    m = np.array(masses)[None, :]
    inr = (g >= 0.6) & (m >= 0.8 - 1e-9) & (m <= 1.2 + 1e-9)
    return float(fall[inr].mean()), float(fall[gains.index(0.6)].mean())


def exact_p(a, b):
    """Two-sided exact permutation p on the difference of mean ranks."""
    x = np.concatenate([a, b])
    r = np.argsort(np.argsort(x)) + 1.0
    for v in np.unique(x):  # average ranks for ties
        r[x == v] = r[x == v].mean()
    n, k = len(x), len(a)
    obs = r[:k].sum()
    mean = k * (n + 1) / 2
    sums = np.array([r[list(c)].sum() for c in itertools.combinations(range(n), k)])
    return float((np.abs(sums - mean) >= abs(obs - mean) - 1e-9).mean())


rows = []
for name, idx in (("in training range", 0), ("gain 0.6", 1)):
    base = [metrics(p)[idx] for k, p in ev["policies"].items() if k.startswith("baseline")]
    priv = [metrics(p)[idx] for k, p in ev["policies"].items() if k.startswith("privileged")]
    assert len(base) == len(priv) == 6
    rows.append((name, np.mean(base), np.mean(priv), sum(p > b for p in priv for b in base) / 36, exact_p(priv, base)))

lines = ["| fall rate | baseline mean (n=6) | privileged mean (n=6) | P(privileged falls more) | exact two-sided p |",
         "|---|---|---|---|---|"]
lines += [f"| {n} | {b:.3f} | {p:.3f} | {pr:.2f} | {pv:.3f} |" for n, b, p, pr, pv in rows]
lines += ["", "Pooled over the original and the separate-clipping trainer (3 seeds each); the two trainers differ, so the 6 "
          "runs per variant are not identically distributed. Evaluation seeds are shared, so this is a descriptive "
          "check, not a clean test."]
(HERE / "results/v2/pooled_rank_tests.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
