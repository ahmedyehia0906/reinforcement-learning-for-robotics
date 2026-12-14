# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Evaluate Task 1 runs, v2 runs and the current actor.h with the unchanged eval_robustness tests.

    python eval_v2.py --jobs 6 --deployed path/to/actor.h

Writes results/v2/eval.json and results/v2/comparison.md. Task 1's results are not touched.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import common
import eval_robustness as er

GROUPS = ("baseline", "privileged", "baseline_v2", "privileged_v2")


def metrics(r, meta):
    fall = np.array([[c["fall_rate"] for c in row] for row in r["grid"]])
    gains, masses = np.array(meta["gains"]), np.array(meta["masses"])
    in_range = (gains[:, None] >= 0.6) & (masses[None, :] >= 0.8) & (masses[None, :] <= 1.2)
    cell = {k: float(np.mean([[c[k] for c in row] for row in r["grid"]])) for k in ("drift", "pitch", "action")}
    delay = {d: r["delay"][i]["fall_rate"] for i, d in enumerate(meta["delays"])}
    return {"grid": float(fall.mean()), "in": float(fall[in_range].mean()),
            "out": float(fall[~in_range].mean()), "gain06": float(fall[meta["gains"].index(0.6)].mean()),
            "delay2": delay[2], "delay3": delay[3], "push": r["push_max"], **cell}


def row(name, m):
    return (f"| {name} | {m['grid']:.3f} | {m['in']:.3f} | {m['out']:.3f} | {m['gain06']:.2f} | "
            f"{m['delay2']:.2f} / {m['delay3']:.2f} | {m['push']:.4f} | {m['drift']:.3f} | "
            f"{m['pitch']:.3f} | {m['action']:.3f} |")


def table(results, meta):
    m = {name: metrics(r, meta) for name, r in results.items()}
    lines = ["| policy | falls grid | in range | outside | gain 0.6 | delay 2/3 | push (N s) | drift (m) | "
             "abs pitch (rad) | abs action |", "|---|" + "---|" * 9]
    lines += [row(name, m[name]) for name in m]
    for group in GROUPS:
        seeds = [m[n] for n in m if n.rsplit("_s", 1)[0] == group]
        mean = {k: float(np.mean([s[k] for s in seeds])) for k in seeds[0]}
        lines.append(row(f"**{group} mean (n={len(seeds)})**", mean))
    return "\n".join(lines) + "\n", m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--deployed", type=Path, required=True)
    args = parser.parse_args()

    policies = []
    for runs in (common.HERE / "runs", common.HERE / "runs" / "v2"):
        policies += [(p.parent.name, p) for p in sorted(runs.glob("*_s*/best_model.cleanrl_model"))
                     if (p.parent / "DONE").exists()]
    policies.append(("deployed", args.deployed.resolve()))
    assert len(policies) == 13, [n for n, _ in policies]

    with ProcessPoolExecutor(args.jobs) as pool:
        results = dict(pool.map(er.evaluate_policy, policies))

    meta = {"episodes": er.EPISODES, "steps": er.STEPS, "base_seed": er.BASE_SEED, "gains": er.GAINS,
            "masses": er.MASSES, "delays": er.DELAYS, "push_impulses": er.PUSH_IMPULSES}
    out = common.HERE / "results" / "v2"
    (out / "eval.json").write_text(json.dumps({"meta": meta, "policies": results}, indent=1))
    text, m = table(results, meta)
    (out / "comparison.md").write_text("# All policies, same tests and evaluation seeds\n\n" + text)
    print(text)

    old = json.loads((common.HERE / "results" / "eval.json").read_text())["policies"]
    for name, r in old.items():
        assert r == results[name], f"{name} does not reproduce Task 1's evaluation"
    print("Task 1 policies reproduce results/eval.json exactly")


if __name__ == "__main__":
    main()
