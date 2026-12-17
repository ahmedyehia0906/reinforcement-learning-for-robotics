# SPDX-License-Identifier: Apache-2.0
"""How jerky is each policy when the wheel velocity comes from encoder ticks, as on the robot?

MuJoCo, final domain randomization, 10 episodes of 10 s, no push. Run with the MuJoCo Python:
    python jerk_check.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOFTWARE = HERE.parent
sys.path.insert(0, str(SOFTWARE / "07-privileged-critic"))

from eval_robustness import make_env  # noqa: E402
from policy import NumpyActor, actor_from_header  # noqa: E402
from train import final_dr  # noqa: E402

POLICIES = {
    "deployed": SOFTWARE / "04-domain-randomization/balance_bot_fixes/actor.h",
    "privileged_s44": SOFTWARE / "07-privileged-critic/policies/privileged_s44_actor.h",
    "baseline_v2_s43": SOFTWARE / "07-privileged-critic/policies/baseline_v2_s43_actor.h",
    "isaac_baseline": HERE / "policies/isaac_baseline_e2_s0_actor.h",
    "isaac_privileged": HERE / "policies/isaac_privileged_e2_s5_actor.h",
}
TICK = 2 * np.pi / 420          # rad per encoder count
Q = TICK / 0.005                # rad/s per count in one 200 Hz step
EPISODES = 10


def gains(actor):
    """Change of the left action per unit of each input, around upright."""
    out = []
    for i, h in enumerate([0.01, 0.05, 0.1, 0.1]):
        e = np.zeros(4, np.float32)
        e[i] = h
        out.append((np.asarray(actor(e)) - np.asarray(actor(-e)))[0] / (2 * h))
    return out


def run(actor, encoder, boost=1.0, alpha=0.0):
    """Mean action change per step, pitch std (deg) and falls."""
    changes, pitches, falls = [], [], 0
    for ep in range(EPISODES):
        env = make_env(final_dr())
        obs, _ = env.reset(seed=1000 + ep)
        ticks = np.floor(env.data.qpos[7:9] / TICK)
        filtered, last = np.zeros(2), None
        for step in range(2000):
            o = np.array(obs, np.float32)
            new = np.floor(env.data.qpos[7:9] / TICK)
            if encoder:
                o[2:4] = (new - ticks) * Q
            ticks = new
            filtered = alpha * filtered + (1 - alpha) * np.clip(actor(o), -1, 1)
            u = np.clip(filtered * boost, -1, 1).astype(np.float32)
            obs, _, fell, _, _ = env.step(u.copy())
            if last is not None and step > 200:
                changes.append(np.abs(u - last).mean())
                pitches.append(env._pitch)
            last = u
            if fell:
                falls += 1
                break
        env.close()
    return np.mean(changes), np.degrees(np.std(pitches)), falls


if __name__ == "__main__":
    actors = {k: NumpyActor(actor_from_header(v)) for k, v in POLICIES.items()}
    print("policy            gain: pitch  rate  wheel_l  wheel_r")
    for k, a in actors.items():
        print(f"{k:18s}" + "".join(f"{g:8.2f}" for g in gains(a)))
    for k, a in actors.items():
        for label, enc in (("smooth wheel speed", False), ("encoder ticks", True)):
            c, p, f = run(a, enc)
            print(f"{k:18s} {label:20s} change {c:.3f}  pitch std {p:.2f} deg  falls {f}/{EPISODES}")
    for k in ("isaac_baseline", "isaac_privileged"):
        for label, kw in (("boost 0.7", dict(boost=0.7)), ("alpha 0.5", dict(alpha=0.5)),
                          ("alpha 0.7", dict(alpha=0.7)), ("boost 0.7 alpha 0.5", dict(boost=0.7, alpha=0.5))):
            c, p, f = run(actors[k], True, **kw)
            print(f"{k:18s} {label:20s} change {c:.3f}  pitch std {p:.2f} deg  falls {f}/{EPISODES}")
