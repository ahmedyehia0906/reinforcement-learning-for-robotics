# SPDX-License-Identifier: Apache-2.0
"""MuJoCo side: statistics of the 7 privileged critic inputs (07-privileged-critic env) under the deployed actor, 64 episodes,
kicks as in parity_stats_mujoco, push at 2 s, no noise or randomization. Writes results/priv_obs_mujoco.npz."""
import sys
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07-privileged-critic"))
from balance_bot_env_priv import PrivilegedBalanceBotEnv
import common
from actor_np import HeaderActor

actor = HeaderActor(HERE.parent / "04-domain-randomization/balance_bot_fixes/actor.h")
kicks = np.random.default_rng(0).uniform(-0.5, 0.5, 128)[:64]
P = np.zeros((64, 2000, 7))
for e in range(64):
    env = PrivilegedBalanceBotEnv(mjcf_path=common.MJCF_PATH, domain_rand=None)
    env.reset(seed=e)
    d, m = env.data, env.model
    d.qvel[4] = kicks[e]; mujoco.mj_forward(m, d); env._pitch = 0.0
    obs = env._get_obs()
    for i in range(2000):
        a = np.clip(actor(obs[:4]), -1, 1)
        d.xfrc_applied[env._chassis_id, :] = 0.0
        if i == 400:
            d.xfrc_applied[env._chassis_id, 0] = 0.3
        d.ctrl[env.left_motor_id], d.ctrl[env.right_motor_id] = a
        mujoco.mj_step(m, d)
        obs = env._get_obs()
        P[e, i] = obs[4:]
np.savez(HERE / "results/priv_obs_mujoco.npz", P=P)
print("MuJoCo priv obs rms per dim:", np.sqrt((P ** 2).mean((0, 1))).round(4))
