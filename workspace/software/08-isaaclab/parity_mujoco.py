# SPDX-License-Identifier: Apache-2.0
"""MuJoCo side of the parity check (run with the MuJoCo Python): closed loop with each actor.h, no noise, no DR,
fixed initial pitch rate, one horizontal push at t = 2 s. Writes results/parity_mujoco.npz."""
import sys
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "04-domain-randomization"))
from balance_bot_env_dr import BalanceBotEnv
from actor_np import HeaderActor

SOFT = HERE.parent
ACTORS = {
    "deployed": SOFT / "04-domain-randomization/balance_bot_fixes/actor.h",
    "baseline_v2_s43": SOFT / "07-privileged-critic/policies/baseline_v2_s43_actor.h",
}
KICK, PUSH_N, PUSH_T, STEPS = 0.3, 0.3, 2.0, 2000
MJCF = HERE.parents[1] / "mechanical/FreeCAD/bala2-fire/bala2-fire-simplified.xml"


def pitch_true(data, cid):
    up_b = data.xmat[cid].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
    return -np.arctan2(up_b[0], up_b[2])


def run(actor=None, actions=None):
    env = BalanceBotEnv(mjcf_path=MJCF, domain_rand=None)
    env.reset(seed=0)
    d, m = env.data, env.model
    d.qvel[4] = KICK
    mujoco.mj_forward(m, d)
    env._pitch = 0.0
    obs = env._get_obs()
    cid = env._chassis_id
    log = {k: [] for k in ("t", "obs", "act", "pitch", "wheel_true", "x")}
    for i in range(STEPS):
        a = actions[i] if actions is not None else np.clip(actor(obs), -1, 1)
        d.xfrc_applied[cid, :] = 0.0
        if abs(i * 0.005 - PUSH_T) < 1e-9:
            d.xfrc_applied[cid, 0] = PUSH_N
        d.ctrl[env.left_motor_id], d.ctrl[env.right_motor_id] = a
        mujoco.mj_step(m, d)
        env._step += 1
        obs = env._get_obs()
        log["t"].append((i + 1) * 0.005); log["obs"].append(obs.copy()); log["act"].append(np.array(a))
        log["pitch"].append(pitch_true(d, cid)); log["x"].append(d.qpos[0])
        log["wheel_true"].append([d.qvel[6], d.qvel[7]])
    return {k: np.array(v) for k, v in log.items()}


def main():
    out = {}
    for name, path in ACTORS.items():
        r = run(actor=HeaderActor(path))
        for k, v in r.items():
            out[f"{name}/{k}"] = v
        print(name, "max |pitch| %.3f" % np.abs(r["pitch"]).max(), "final x %.3f" % r["x"][-1])
    np.savez(HERE / "results/parity_mujoco.npz", **out)


if __name__ == "__main__":
    main()
