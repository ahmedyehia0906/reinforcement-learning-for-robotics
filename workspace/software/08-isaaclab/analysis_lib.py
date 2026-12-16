# SPDX-License-Identifier: Apache-2.0
"""Shared helpers: metrics of a MuJoCo eval result, rank tests and effect sizes."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent


def load(path):
    d = json.loads(Path(path).read_text())
    return d["meta"], d["policies"]


def metrics(r, meta):
    fall = np.array([[c["fall_rate"] for c in row] for row in r["grid"]])
    gains, masses = np.array(meta["gains"]), np.array(meta["masses"])
    in_range = (gains[:, None] >= 0.6) & (masses[None, :] >= 0.8 - 1e-9) & (masses[None, :] <= 1.2 + 1e-9)
    cell = {k: float(np.mean([[c[k] for c in row] for row in r["grid"]])) for k in ("drift", "pitch", "action")}
    out = {"grid": float(fall.mean()), "in": float(fall[in_range].mean()), "out": float(fall[~in_range].mean()),
           "gain06": float(fall[meta["gains"].index(0.6)].mean()), "gain04": float(fall[0].mean()), **cell}
    if "delay" in r and len(r["delay"]) == len(meta["delays"]):
        delay = {d: r["delay"][i]["fall_rate"] for i, d in enumerate(meta["delays"])}
        out.update({"delay2": delay.get(2, np.nan), "delay3": delay.get(3, np.nan)})
    if "push_max" in r:
        out["push"] = r["push_max"]
    return out


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def compare(a, b, n_boot=10000, seed=0):
    """a vs b (e.g. privileged vs baseline): means, exact Mann-Whitney p (two-sided), Cliff's delta, bootstrap CI of mean diff."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
        p = 1.0
    else:
        p = float(stats.mannwhitneyu(a, b, alternative="two-sided", method="auto").pvalue)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(a.mean() - b.mean()),
            "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "p": p,
            "cliffs_delta": cliffs_delta(a, b)}


def mmm(values):
    v = np.asarray(values, float)
    return f"{v.mean():.3f} [{v.min():.3f}, {v.max():.3f}]"
