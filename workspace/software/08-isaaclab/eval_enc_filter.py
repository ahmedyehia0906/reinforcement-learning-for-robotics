# SPDX-License-Identifier: Apache-2.0
"""MuJoCo evaluation as the firmware runs it: encoder counts (random start position inside a count), velocity over N steps,
output low-pass, deadband, boost; optionally weaker motors with a dead zone. Held-out seeds 3000+.

    python eval_enc_filter.py --jobs 5 --out results/enc_filter_eval.json            (MuJoCo Python)
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent
sys.path.insert(0, str(SOFT / "07-privileged-critic"))

TICK = 2 * np.pi / 420
WHEEL_CM = 2.25
OLD = {
    "deployed": SOFT / "04-domain-randomization/balance_bot_fixes/actor.h",
    "baseline_v2_s43": SOFT / "07-privileged-critic/policies/baseline_v2_s43_actor.h",
    "privileged_s44": SOFT / "07-privileged-critic/policies/privileged_s44_actor.h",
    "isaac_baseline": HERE / "policies/isaac_baseline_e2_s0_actor.h",
    "isaac_privileged": HERE / "policies/isaac_privileged_e2_s5_actor.h",
}
DEFAULT = dict(boost=1.0, alpha=0.0, db=0.0, n=1)
TUNED = dict(boost=1.2523, alpha=0.8645, db=0.2107, n=4)         # what worked on the robot for the old Isaac policies
PLANTS = {"nominal": (1.0, 0.0), "weak_motor": (0.6, 0.05), "weaker_motor": (0.4, 0.10)}   # extra gain, dead zone
EPISODES, STEPS, SEED0 = 10, 2000, 3000


def cell(job):
    label, header, settings, plant = job
    from eval_robustness import make_env
    from policy import NumpyActor, actor_from_header
    from train import final_dr
    actor = NumpyActor(actor_from_header(Path(header)))
    g, dz = PLANTS[plant]
    n, alpha, db, boost = settings["n"], settings["alpha"], settings["db"], settings["boost"]
    falls, chg, pit, whl, drift, cmdm = 0, [], [], [], [], []
    for ep in range(EPISODES):
        rng = np.random.default_rng(SEED0 + ep)
        env = make_env(final_dr())
        obs, _ = env.reset(seed=SEED0 + ep)
        phase = rng.random(2)                       # power-on position inside one count
        count = lambda: np.floor(env.data.qpos[7:9] / TICK + phase)
        hist = [count()] * (n + 1)
        filt, last = np.zeros(2), None
        theta0 = env.data.qpos[7:9].copy()
        fell = False
        for step in range(STEPS):
            hist.append(count()); hist = hist[-(n + 1):]
            o = np.array(obs, np.float32)
            o[2:4] = (hist[-1] - hist[0]) * TICK / (n * 0.005)
            filt = alpha * filt + (1 - alpha) * np.clip(actor(o), -1, 1)
            act = np.where(np.abs(filt) < db, 0.0, filt)
            cmd = np.clip(act * boost, -1, 1)
            u = g * np.sign(cmd) * np.maximum(np.abs(cmd) - dz, 0.0)
            obs, _, term, _, _ = env.step(u.astype(np.float32))
            if step >= 200:
                pit.append(env._pitch); whl.append(float(o[2:4].mean()))
                if last is not None:
                    chg.append(np.abs(cmd - last).mean())
                cmdm.append(np.abs(cmd).mean())
            last = cmd
            if term:
                fell = True
                break
        falls += fell
        if not fell:
            drift.append(float(np.abs(env.data.qpos[7:9] - theta0).mean() * WHEEL_CM))
        env.close()
    return dict(policy=label, settings=settings, plant=plant, falls=int(falls), episodes=EPISODES,
                action_change=float(np.mean(chg)) if chg else None,
                pitch_std_deg=float(np.degrees(np.std(pit))) if pit else None,
                wheel_rms=float(np.sqrt(np.mean(np.square(whl)))) if whl else None,
                drift_cm=float(np.mean(drift)) if drift else None, mean_cmd=float(np.mean(cmdm)) if cmdm else None)


def new_policies(runs_dir):
    """Every finished run named enc*_baseline_s<seed>: (label, header, settings from its timings.json)."""
    out = []
    for d in sorted(runs_dir.glob("enc*_baseline_s*")):
        if not (d / "DONE").exists():
            continue
        t = json.loads((d / "timings.json").read_text())
        out.append((d.name.replace("_baseline", ""), d / "actor.h",
                    dict(boost=1.0, alpha=t.get("act_alpha", 0.0), db=0.0, n=max(1, t.get("enc_window", 1)))))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", type=Path, default=HERE / "results/enc_filter_eval.json")
    ap.add_argument("--old-only", action="store_true")
    ap.add_argument("--posthoc-boost", type=float, nargs="*", default=[], help="extra runs of the new policies with a higher motor boost (not in the pre-registered plan)")
    ap.add_argument("--new-only", action="store_true")
    a = ap.parse_args()
    items = []
    if not a.new_only:
        for k, h in OLD.items():
            items += [(f"{k} @default", h, DEFAULT), (f"{k} @robot-tuned", h, TUNED)]
    if not a.old_only:
        for lab, h, s in new_policies(HERE / "runs/isaac"):
            items.append((lab, h, s))
            items += [(f"{lab} @boost{b:g} (post hoc)", h, dict(s, boost=b)) for b in a.posthoc_boost]
    jobs = [(lab, str(h), s, p) for lab, h, s in items for p in PLANTS]
    with Pool(a.jobs) as pool:
        res = []
        for r in pool.imap_unordered(cell, jobs):
            res.append(r)
            print(f"{r['policy']:34s} {r['plant']:13s} falls {r['falls']}/{r['episodes']}  change {r['action_change']}  pitch {r['pitch_std_deg']}", flush=True)
    a.out.write_text(json.dumps(res, indent=1))
