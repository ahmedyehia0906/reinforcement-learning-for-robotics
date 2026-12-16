# SPDX-License-Identifier: Apache-2.0
"""MuJoCo side of the statistical parity check: 128 episodes per actor, fixed kicks, push of 0.3 N at t = 2 s,
no noise, no domain randomization. Writes results/parity_stats_mujoco_nofric.npz."""
import sys
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "04-domain-randomization"))
from balance_bot_env_dr import BalanceBotEnv
from actor_np import HeaderActor
from parity_mujoco import ACTORS, MJCF, pitch_true  # noqa: E402  (module-level run is guarded below)

N, STEPS, PUSH_I, PUSH_N = 24, 2000, 400, 0.3
kicks = np.random.default_rng(0).uniform(-0.5, 0.5, N)
out = {"kicks": kicks}
for name, path in ACTORS.items():
    actor = HeaderActor(path)
    P = np.zeros((N, STEPS)); R = np.zeros((N, STEPS)); W = np.zeros((N, STEPS, 2)); A = np.zeros((N, STEPS, 2)); X = np.zeros((N, STEPS)); fell = np.zeros(N, bool)
    for e in range(N):
        env = BalanceBotEnv(mjcf_path=MJCF, domain_rand=None)
        env.reset(seed=e)
        d, m = env.data, env.model
        m.dof_frictionloss[:] = 0.0
        d.qvel[4] = kicks[e]
        mujoco.mj_forward(m, d)
        env._pitch = 0.0
        obs = env._get_obs()
        cid = env._chassis_id
        for i in range(STEPS):
            a = np.clip(actor(obs), -1, 1)
            d.xfrc_applied[cid, :] = 0.0
            if i == PUSH_I:
                d.xfrc_applied[cid, 0] = PUSH_N
            d.ctrl[env.left_motor_id], d.ctrl[env.right_motor_id] = a
            mujoco.mj_step(m, d)
            obs = env._get_obs()
            P[e, i], R[e, i], W[e, i], A[e, i], X[e, i] = obs[0], obs[1], obs[2:4], a, d.qpos[0]
            if abs(obs[0]) > np.radians(30):
                fell[e] = True
                P[e, i:], R[e, i:], W[e, i:], A[e, i:], X[e, i:] = np.nan, np.nan, np.nan, np.nan, np.nan
                break
    for k, v in (("pitch", P), ("rate", R), ("wheel", W), ("action", A), ("x", X), ("fell", fell)):
        out[f"{name}/{k}"] = v
    print(name, "falls", fell.mean(), "rms pitch", np.sqrt(np.nanmean(P ** 2)), flush=True)
np.savez(HERE / "results/parity_stats_mujoco_nofric.npz", **out)
