# SPDX-License-Identifier: Apache-2.0
"""MuJoCo: how well does the complementary-filter pitch track the true pitch in closed loop (8 episodes, deployed actor)?"""
import sys
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "04-domain-randomization"))
from balance_bot_env_dr import BalanceBotEnv
from actor_np import HeaderActor
from parity_mujoco import ACTORS, MJCF, pitch_true
actor = HeaderActor(ACTORS["deployed"])
kicks = np.random.default_rng(0).uniform(-0.5, 0.5, 8)
err, acc_err = [], []
for e in range(8):
    env = BalanceBotEnv(mjcf_path=MJCF, domain_rand=None); env.reset(seed=e)
    d, m = env.data, env.model; d.qvel[4] = kicks[e]; mujoco.mj_forward(m, d); env._pitch = 0.0; obs = env._get_obs()
    for i in range(1500):
        a = np.clip(actor(obs), -1, 1); d.ctrl[:] = a; mujoco.mj_step(m, d); obs = env._get_obs()
        err.append(obs[0] - pitch_true(d, env._chassis_id))
        ax, _, az = d.sensor("imu_accel").data
        acc_err.append(-np.arctan2(ax, az) - pitch_true(d, env._chassis_id))
err = np.array(err); acc_err = np.array(acc_err)
print("MJ filter-pitch minus true pitch: mean %.4f std %.4f ; accel-only pitch minus true: std %.4f" % (err.mean(), err.std(), acc_err.std()))
